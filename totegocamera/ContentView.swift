import SwiftUI
import Vision
import UIKit
import CoreImage

struct ContentView: View {
    @State private var selectedImage: UIImage?
    @State private var processedImages: [UIImage] = []
    @State private var gridSize: Int = 3
    
    var body: some View {
        VStack {
            if let image = selectedImage {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFit()
                    .frame(height: 250)
                    .padding()
                
                Button("Detect Tote and Analyze Stains") {
                    processImage(image, grid: gridSize)
                }
                .padding(.bottom)
                
                HStack {
                    Button("3×3") { gridSize = 3 }
                    Button("6×6") { gridSize = 6 }
                }
                
                ScrollView {
                    LazyVGrid(columns: Array(repeating: GridItem(.flexible()), count: gridSize)) {
                        ForEach(processedImages.indices, id: \.self) { idx in
                            Image(uiImage: processedImages[idx])
                                .resizable()
                                .scaledToFit()
                                .border(Color.gray)
                        }
                    }
                }
            } else {
                Button("Load Example Image") {
                    if let testImage = UIImage(named: "totebag.jpg") {
                        selectedImage = testImage
                    }
                }
            }
        }
        .padding()
    }
    
    func processImage(_ image: UIImage, grid: Int) {
        guard let cgImage = image.cgImage else { return }
        let request = VNDetectRectanglesRequest { request, error in
            guard let rect = (request.results as? [VNRectangleObservation])?.first else { return }
            
            // Perspective correction + grayscale
            let corrected = image.perspectiveCorrected(rect: rect)
            let grayscale = corrected.toGrayscale()
            
            // Divide into grid
            let pieces = grayscale.divideIntoGrid(rows: grid, cols: grid)
            
            // Analyze each cropped piece
            var analyzed: [UIImage] = []
            for piece in pieces {
                let thresholded = piece.thresholded(level: 0.55)
                let variance = piece.localVariance()
                let contours = piece.detectContours(in: thresholded)
                let filtered = piece.filterStainContours(contours)

                var annotated = piece.drawContours(filtered)

                // Highlight pieces with high texture variance
                if variance > 10 { // tune this threshold
                    annotated = annotated.drawBorder(color: .red)
                }

                analyzed.append(annotated)
            }

            DispatchQueue.main.async {
                processedImages = analyzed
            }
        }
        
        request.minimumConfidence = 0.7
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        try? handler.perform([request])
    }
}

// MARK: - UIImage Extensions

extension UIImage {
    // MARK: - Vision Contour Detection
    func localVariance() -> Float {
        guard let cg = self.cgImage,
              let data = cg.dataProvider?.data,
              let ptr = CFDataGetBytePtr(data) else { return 0 }
        
        let bytesPerPixel = cg.bitsPerPixel / 8
        let width = cg.width
        let height = cg.height
        var sum: Float = 0
        var sumSq: Float = 0
        let count = width * height
        
        for y in 0..<height {
            for x in 0..<width {
                let idx = y * cg.bytesPerRow + x * bytesPerPixel
                let gray = Float(ptr[idx]) / 255.0
                sum += gray
                sumSq += gray * gray
            }
        }
        
        let mean = sum / Float(count)
        return sumSq / Float(count) - mean * mean
    }

    func detectContours(in image: UIImage) -> [VNContour] {
        guard let cgImage = image.cgImage else { return [] }
        let request = VNDetectContoursRequest()
        request.contrastAdjustment = 1.0
        request.detectsDarkOnLight = true
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        try? handler.perform([request])
        if let observation = request.results?.first {
            return observation.topLevelContours
        }
        return []
    }

    func contourComplexity(_ path: CGPath) -> CGFloat {
        let bounds = path.boundingBox
        var totalLength: CGFloat = 0
        var lastPoint: CGPoint = .zero
        var firstPoint: Bool = true

        path.applyWithBlock { elementPointer in
            let element = elementPointer.pointee
            let points = element.points

            switch element.type {
            case .moveToPoint:
                lastPoint = points[0]
                firstPoint = false
            case .addLineToPoint:
                if !firstPoint {
                    let dx = points[0].x - lastPoint.x
                    let dy = points[0].y - lastPoint.y
                    totalLength += sqrt(dx*dx + dy*dy)
                    lastPoint = points[0]
                }
            case .closeSubpath:
                break
            default:
                break
            }
        }

        let area = bounds.width * bounds.height
        return totalLength / max(area, 0.0001)
    }

    func meanSaturation() -> CGFloat {
        guard let ciImage = CIImage(image: self) else { return 0 }
        let satFilter = CIFilter(name: "CIAreaAverage", parameters: [kCIInputImageKey: ciImage])!
        let context = CIContext()
        guard let output = satFilter.outputImage,
              let bitmap = context.createCGImage(output, from: output.extent) else { return 0 }

        let data = CFDataGetBytePtr(bitmap.dataProvider!.data)!
        let r = CGFloat(data[0]) / 255.0
        let g = CGFloat(data[1]) / 255.0
        let b = CGFloat(data[2]) / 255.0

        var h: CGFloat = 0, s: CGFloat = 0, l: CGFloat = 0, a: CGFloat = 0
        UIColor(red: r, green: g, blue: b, alpha: 1.0).getHue(&h, saturation: &s, brightness: &l, alpha: &a)
        return s
    }

    func filterStainContours(_ contours: [VNContour]) -> [VNContour] {
        let avgSaturation = self.meanSaturation()
        return contours.filter { contour in
            let path = contour.normalizedPath
            let bounds = path.boundingBox
            let aspectRatio = bounds.width / bounds.height
            let complexity = contourComplexity(path)

            // --- RULE 1: reject geometric shapes (logos)
            if (aspectRatio > 0.8 && aspectRatio < 1.2 && bounds.width > 0.5) { return false }

            // --- RULE 2: reject tiny specs
            if (bounds.width < 0.02 || bounds.height < 0.02) { return false }

            // --- RULE 3: reject low-complexity contours (smooth edges)
            if (complexity < 15) { return false }

            // --- RULE 4: reject strong color regions (likely printed)
            if (avgSaturation > 0.4) { return false }

            return true
        }
    }

    // MARK: - Drawing Helpers
    func drawBorder(color: UIColor) -> UIImage {
        UIGraphicsBeginImageContextWithOptions(self.size, false, 0)
        self.draw(at: .zero)
        let ctx = UIGraphicsGetCurrentContext()!
        ctx.setStrokeColor(color.cgColor)
        ctx.setLineWidth(10)
        ctx.stroke(CGRect(origin: .zero, size: self.size))
        let result = UIGraphicsGetImageFromCurrentImageContext()!
        UIGraphicsEndImageContext()
        return result
    }
    
    func drawContours(_ contours: [VNContour]) -> UIImage {
        UIGraphicsBeginImageContextWithOptions(self.size, false, 0)
        self.draw(at: .zero)
        UIColor.red.setStroke()
        let ctx = UIGraphicsGetCurrentContext()!
        let scaleX = self.size.width
        let scaleY = self.size.height
        
        for contour in contours {
            let path = contour.normalizedPath
            var transform = CGAffineTransform(scaleX: scaleX, y: scaleY)
            let cgPath = path.copy(using: &transform)!
            ctx.addPath(cgPath)
            ctx.setLineWidth(2)
            ctx.strokePath()
        }
        let result = UIGraphicsGetImageFromCurrentImageContext()!
        UIGraphicsEndImageContext()
        return result
    }

    // MARK: - Core Image Processing
    func toGrayscale() -> UIImage {
        guard let cgImage = self.cgImage else { return self }
        let ciImage = CIImage(cgImage: cgImage)
        let filter = CIFilter(name: "CIPhotoEffectMono")!
        filter.setValue(ciImage, forKey: kCIInputImageKey)
        let context = CIContext()
        if let output = filter.outputImage,
           let cgResult = context.createCGImage(output, from: output.extent) {
            return UIImage(cgImage: cgResult)
        }
        return self
    }
    
    func thresholded(level: Float = 0.6) -> UIImage {
        guard let cgImage = self.cgImage else { return self }
        let ciImage = CIImage(cgImage: cgImage)
        let filter = CIFilter(name: "CIColorControls")!
        filter.setValue(ciImage, forKey: kCIInputImageKey)
        filter.setValue(1.5, forKey: kCIInputContrastKey)
        filter.setValue(0, forKey: kCIInputBrightnessKey)
        filter.setValue(0, forKey: kCIInputSaturationKey)
        
        let thresholdKernel = CIColorKernel(source:
            "kernel vec4 thresholdFilter(__sample image, float level) {" +
            "  float luma = dot(image.rgb, vec3(0.299, 0.587, 0.114));" +
            "  float mask = step(level, luma);" +
            "  return vec4(vec3(mask), 1.0);" +
            "}"
        )!
        
        let args: [Any] = [filter.outputImage!, level]
        let output = thresholdKernel.apply(extent: ciImage.extent, arguments: args)!
        let context = CIContext()
        if let cgResult = context.createCGImage(output, from: output.extent) {
            return UIImage(cgImage: cgResult)
        }
        return self
    }
    
    func perspectiveCorrected(rect: VNRectangleObservation) -> UIImage {
        guard let cgImage = self.cgImage else { return self }
        let t = CGAffineTransform.identity
            .scaledBy(x: CGFloat(cgImage.width), y: CGFloat(cgImage.height))
        let topLeft = rect.topLeft.applying(t)
        let topRight = rect.topRight.applying(t)
        let bottomLeft = rect.bottomLeft.applying(t)
        let bottomRight = rect.bottomRight.applying(t)
        
        let ciImage = CIImage(cgImage: cgImage)
        let perspective = CIFilter(name: "CIPerspectiveCorrection")!
        perspective.setValue(ciImage, forKey: kCIInputImageKey)
        perspective.setValue(CIVector(cgPoint: topLeft), forKey: "inputTopLeft")
        perspective.setValue(CIVector(cgPoint: topRight), forKey: "inputTopRight")
        perspective.setValue(CIVector(cgPoint: bottomRight), forKey: "inputBottomRight")
        perspective.setValue(CIVector(cgPoint: bottomLeft), forKey: "inputBottomLeft")
        
        let context = CIContext()
        if let output = perspective.outputImage,
           let cgResult = context.createCGImage(output, from: output.extent) {
            return UIImage(cgImage: cgResult)
        }
        return self
    }
    
    func divideIntoGrid(rows: Int, cols: Int) -> [UIImage] {
        guard let cgImage = self.cgImage else { return [] }
        let width = cgImage.width / cols
        let height = cgImage.height / rows
        
        var pieces: [UIImage] = []
        for row in 0..<rows {
            for col in 0..<cols {
                let rect = CGRect(x: col * width, y: row * height, width: width, height: height)
                if let cropped = cgImage.cropping(to: rect) {
                    pieces.append(UIImage(cgImage: cropped))
                }
            }
        }
        return pieces
    }
}

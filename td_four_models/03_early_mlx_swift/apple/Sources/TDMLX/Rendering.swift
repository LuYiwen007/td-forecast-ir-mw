import Foundation
import AppKit
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

func renderForecast(
    background: [Float], width: Int, height: Int, result: ForecastResult, output: URL
) throws {
    guard background.count == width * height else {
        throw ForecastFailure("The current-IR background shape must match the original image")
    }
    // Display scaling only; these bytes are never fed back into the model.
    let bytes: [UInt8] = background.map { UInt8(max(0, min(255, ($0 * 255).rounded()))) }
    guard let provider = CGDataProvider(data: Data(bytes) as CFData),
          let image = CGImage(width: width, height: height, bitsPerComponent: 8,
              bitsPerPixel: 8, bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
              bitmapInfo: CGBitmapInfo(rawValue: 0), provider: provider,
              decode: nil, shouldInterpolate: false, intent: .defaultIntent),
          let context = CGContext(data: nil, width: width, height: height,
              bitsPerComponent: 8, bytesPerRow: width * 4,
              space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
    else { throw ForecastFailure("Cannot create rendering context") }
    context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    // Draw the byte-backed image before changing the drawing coordinate system;
    // then use top-left coordinates only for geometric/text annotations.
    context.translateBy(x: 0, y: CGFloat(height))
    context.scaleBy(x: 1, y: -1)
    let scale = CGFloat(max(width, height)) / 640
    let radius = max(3, 6 * scale)
    context.setLineWidth(max(1, 2 * scale))
    for detection in result.detections {
        let current = CGPoint(x: detection.current_x, y: detection.current_y)
        let future = CGPoint(x: detection.future_x, y: detection.future_y)
        context.setStrokeColor(NSColor.cyan.cgColor)
        context.strokeEllipse(in: CGRect(x: current.x - radius, y: current.y - radius,
                                        width: radius * 2, height: radius * 2))
        context.setStrokeColor(NSColor.systemOrange.cgColor)
        context.move(to: current)
        context.addLine(to: future)
        context.strokePath()
        if detection.future_in_frame {
            context.setFillColor(NSColor.systemOrange.cgColor)
            context.fillEllipse(in: CGRect(x: future.x - radius, y: future.y - radius,
                                          width: radius * 2, height: radius * 2))
        }
    }
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(cgContext: context, flipped: true)
    let font = NSFont.systemFont(ofSize: max(9, 13 * scale), weight: .semibold)
    let attributes: [NSAttributedString.Key: Any] = [
        .font: font, .foregroundColor: NSColor.white,
        .backgroundColor: NSColor.black.withAlphaComponent(0.75),
    ]
    let title = result.model.contains("SMOKE") ? "PIPELINE SMOKE | Current IR background | T+24h" :
        (result.model_trained ? "Current IR background | Forecast T+24h" :
        "UNTRAINED DEMO | Current IR background | T+24h")
    (title as NSString).draw(at: CGPoint(x: 6, y: 6), withAttributes: attributes)
    for (index, detection) in result.detections.enumerated() {
        let confidence = detection.grade_probabilities.max() ?? 0
        let label = String(format: "#%d T+24h %@ %.0f%%%@", index + 1, detection.future_grade, confidence * 100,
                           detection.future_in_frame ? "" : " (outside frame)")
        let textWidth = (label as NSString).size(withAttributes: attributes).width
        let x = detection.future_in_frame ? min(max(0, detection.future_x + 8), Double(max(0, CGFloat(width) - textWidth))) : 6
        let y = detection.future_in_frame ? min(max(28, detection.future_y + 8), Double(max(28, height - 24))) : Double(28 + index * 21)
        (label as NSString).draw(at: CGPoint(x: x, y: y), withAttributes: attributes)
    }
    NSGraphicsContext.restoreGraphicsState()
    guard let rendered = context.makeImage(),
          let destination = CGImageDestinationCreateWithURL(output as CFURL,
              UTType.png.identifier as CFString, 1, nil)
    else { throw ForecastFailure("Cannot create output PNG") }
    CGImageDestinationAddImage(destination, rendered, nil)
    guard CGImageDestinationFinalize(destination) else {
        throw ForecastFailure("Failed to write \(output.path)")
    }
}

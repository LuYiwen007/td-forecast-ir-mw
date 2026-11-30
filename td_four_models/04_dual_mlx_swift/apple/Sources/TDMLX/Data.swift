import Foundation
import CoreML
import MLX

struct ForecastFailure: LocalizedError {
    let message: String
    var errorDescription: String? { message }
    init(_ message: String) { self.message = message }
}

struct TensorFile: Codable {
    let file: String
    let shape: [Int]
    let dtype: String?
}

struct InputBundle: Codable {
    let sample_id: String
    let image_width: Int
    let image_height: Int
    let inputs: [String: TensorFile]
    let current_ir: TensorFile
    let grade_names: [String]
    let targets: [String: TensorFile]?
    let preprocessing_signature: String?
    let preprocessing_json: String?
    let partial: Bool?
}

struct ForecastDetection: Codable {
    let current_x: Double
    let current_y: Double
    let detection_confidence: Double
    let future_x: Double
    let future_y: Double
    let future_grade: String
    let grade_probabilities: [Double]
    let future_in_frame: Bool
}

struct ForecastResult: Codable {
    let sample_id: String
    let model: String
    let model_trained: Bool
    let lead_hours: Int
    let image_width: Int
    let image_height: Int
    let coordinate_convention: String
    let visualization_note: String
    let grade_names: [String]
    let detections: [ForecastDetection]
}

func readFloats(_ tensor: TensorFile, relativeTo directory: URL) throws -> [Float] {
    guard tensor.dtype == nil || tensor.dtype == "float32" else {
        throw ForecastFailure("Expected float32 in \(tensor.file), got \(tensor.dtype ?? "unknown")")
    }
    guard !tensor.shape.isEmpty, tensor.shape.allSatisfy({ $0 > 0 }) else {
        throw ForecastFailure("Invalid tensor shape: \(tensor.shape)")
    }
    let count = tensor.shape.reduce(1, *)
    let data = try Data(contentsOf: directory.appendingPathComponent(tensor.file))
    guard data.count == count * MemoryLayout<Float>.size else {
        throw ForecastFailure("\(tensor.file) has \(data.count) bytes; expected \(count * 4). Use little-endian float32, C-order.")
    }
    // Data may be unaligned. Copy into aligned UInt32 storage before decoding.
    var words = [UInt32](repeating: 0, count: count)
    _ = words.withUnsafeMutableBytes { data.copyBytes(to: $0) }
    let values = words.map { Float(bitPattern: UInt32(littleEndian: $0)) }
    guard values.allSatisfy(\.isFinite) else {
        throw ForecastFailure("Non-finite input found in \(tensor.file)")
    }
    return values
}

func readTensor(_ tensor: TensorFile, relativeTo directory: URL) throws -> MLXArray {
    if tensor.dtype == "int32" {
        let data = try Data(contentsOf: directory.appendingPathComponent(tensor.file))
        let count = tensor.shape.reduce(1, *)
        guard data.count == count * 4 else { throw ForecastFailure("Invalid int32 tensor size") }
        var words = [Int32](repeating: 0, count: count)
        _ = words.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        return MLXArray(words.map { Int32(littleEndian: $0) }, tensor.shape)
    }
    return MLXArray(try readFloats(tensor, relativeTo: directory), tensor.shape)
}

func trainingArrays(manifest: URL) throws -> (InputBundle, [MLXArray]) {
    let bundle = try JSONDecoder().decode(InputBundle.self, from: Data(contentsOf: manifest))
    let directory = manifest.deletingLastPathComponent()
    var arrays: [MLXArray] = []
    for key in ["ir", "mw", "mw_mask"] {
        guard let tensor = bundle.inputs[key] else { throw ForecastFailure("Missing \(key)") }
        arrays.append(try readTensor(tensor, relativeTo: directory))
    }
    guard let targets = bundle.targets else { throw ForecastFailure("Training requires dense targets") }
    for key in ["heatmap", "offset", "future_delta", "grade", "center_mask", "future_position_valid_mask", "grade_valid_mask"] {
        guard let tensor = targets[key] else { throw ForecastFailure("Missing target \(key)") }
        var array = try readTensor(tensor, relativeTo: directory)
        // All dense targets carry a leading batch dimension. Grade is BHW;
        // the other targets are BCHW and must be converted to BHWC.
        if key != "grade" { array = array.transposed(0, 2, 3, 1) }
        arrays.append(array)
    }
    return (bundle, arrays)
}

func inputArrays(manifest: URL) throws -> (InputBundle, [MLXArray]) {
    let bundle = try JSONDecoder().decode(InputBundle.self, from: Data(contentsOf: manifest))
    let directory = manifest.deletingLastPathComponent()
    let arrays = try ["ir", "mw", "mw_mask"].map { name -> MLXArray in
        guard let tensor = bundle.inputs[name] else { throw ForecastFailure("Missing \(name)") }
        return try readTensor(tensor, relativeTo: directory)
    }
    return (bundle, arrays)
}

func predictionProvider(_ outputs: [MLXArray]) throws -> MLFeatureProvider {
    // Core ML's array/feature containers are used only to share the exact decoder
    // with the optional Core ML CLI. All forward/training computation is MLX.
    let names = ["current_heatmap_logits", "current_offset", "future_delta", "future_grade_logits"]
    var features: [String: MLFeatureValue] = [:]
    for (name, nhwc) in zip(names, outputs) {
        let nchw = nhwc.transposed(0, 3, 1, 2)
        let values = nchw.asArray(Float.self)
        let array = try MLMultiArray(shape: nchw.shape.map(NSNumber.init(value:)), dataType: .float32)
        for index in values.indices { array[index] = NSNumber(value: values[index]) }
        features[name] = MLFeatureValue(multiArray: array)
    }
    return try MLDictionaryFeatureProvider(dictionary: features)
}

func sampleManifests(in directory: URL) throws -> [URL] {
    try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        .sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
        .map { $0.appendingPathComponent("manifest.json") }
        .filter { FileManager.default.fileExists(atPath: $0.path) }
}

func multiArray(_ tensor: TensorFile, relativeTo directory: URL) throws -> MLMultiArray {
    let values = try readFloats(tensor, relativeTo: directory)
    let array = try MLMultiArray(shape: tensor.shape.map(NSNumber.init(value:)), dataType: .float32)
    // Newly allocated MLMultiArray is contiguous. Element assignment also avoids dtype assumptions.
    for index in values.indices { array[index] = NSNumber(value: values[index]) }
    return array
}

func sigmoid(_ value: Double) -> Double {
    if value >= 0 { return 1 / (1 + exp(-value)) }
    let e = exp(value)
    return e / (1 + e)
}

func value(_ array: MLMultiArray, _ c: Int, _ y: Int, _ x: Int) -> Double {
    array[[0, c, y, x].map(NSNumber.init(value:))].doubleValue
}

func decodeForecast(
    _ provider: MLFeatureProvider, bundle: InputBundle, threshold: Double,
    maximumDetections: Int, nmsRadiusPixels: Double
) throws -> [ForecastDetection] {
    let outputNames = ["current_heatmap_logits", "current_offset", "future_delta", "future_grade_logits"]
    var arrays: [String: MLMultiArray] = [:]
    for name in outputNames {
        guard let array = provider.featureValue(for: name)?.multiArrayValue else {
            throw ForecastFailure("Missing multi-array model output: \(name)")
        }
        guard array.shape.count == 4, array.shape[0].intValue == 1 else {
            throw ForecastFailure("Output \(name) must have NCHW shape with N=1")
        }
        arrays[name] = array
    }
    let heat = arrays[outputNames[0]]!
    let offset = arrays[outputNames[1]]!
    let delta = arrays[outputNames[2]]!
    let grade = arrays[outputNames[3]]!
    let height = heat.shape[2].intValue
    let width = heat.shape[3].intValue
    guard heat.shape[1].intValue == 1, offset.shape[1].intValue == 2,
          delta.shape[1].intValue == 2, grade.shape[1].intValue == bundle.grade_names.count,
          arrays.values.allSatisfy({ $0.shape[2].intValue == height && $0.shape[3].intValue == width }) else {
        throw ForecastFailure("Output channel counts/spatial sizes do not match the forecast contract")
    }
    var peaks: [(confidence: Double, y: Int, x: Int)] = []
    for y in 0..<height {
        for x in 0..<width {
            let raw = value(heat, 0, y, x)
            guard raw.isFinite else { throw ForecastFailure("Non-finite heatmap output") }
            let confidence = sigmoid(raw)
            guard confidence >= threshold else { continue }
            var localMaximum = true
            for ny in max(0, y - 1)...min(height - 1, y + 1) {
                for nx in max(0, x - 1)...min(width - 1, x + 1) {
                    let other = value(heat, 0, ny, nx)
                    // Deterministically retain the first of equal neighboring values.
                    if other > raw || (other == raw && (ny < y || (ny == y && nx < x))) {
                        localMaximum = false
                    }
                }
            }
            if localMaximum { peaks.append((confidence, y, x)) }
        }
    }
    peaks.sort {
        if $0.confidence != $1.confidence { return $0.confidence > $1.confidence }
        if $0.y != $1.y { return $0.y < $1.y }
        return $0.x < $1.x
    }
    let scaleX = Double(bundle.image_width) / Double(width)
    let scaleY = Double(bundle.image_height) / Double(height)
    var detections: [ForecastDetection] = []
    for peak in peaks {
        let ox = value(offset, 0, peak.y, peak.x)
        let oy = value(offset, 1, peak.y, peak.x)
        let dx = value(delta, 0, peak.y, peak.x)
        let dy = value(delta, 1, peak.y, peak.x)
        let logits = (0..<bundle.grade_names.count).map { value(grade, $0, peak.y, peak.x) }
        guard [ox, oy, dx, dy].allSatisfy(\.isFinite), logits.allSatisfy(\.isFinite) else {
            throw ForecastFailure("Non-finite regression/classification output")
        }
        // current_offset is already sigmoid-bounded by the network. Do not sigmoid twice.
        let currentX = (Double(peak.x) + ox) * scaleX
        let currentY = (Double(peak.y) + oy) * scaleY
        if detections.contains(where: {
            hypot($0.current_x - currentX, $0.current_y - currentY) < nmsRadiusPixels
        }) { continue }
        let maximum = logits.max()!
        let exponentials = logits.map { exp($0 - maximum) }
        let denominator = exponentials.reduce(0, +)
        let probabilities = exponentials.map { $0 / denominator }
        let gradeIndex = probabilities.indices.max(by: { probabilities[$0] < probabilities[$1] })!
        // Future displacement is normalized by full image W/H, not output-grid W/H.
        let futureX = currentX + dx * Double(bundle.image_width)
        let futureY = currentY + dy * Double(bundle.image_height)
        detections.append(ForecastDetection(
            current_x: currentX, current_y: currentY, detection_confidence: peak.confidence,
            future_x: futureX, future_y: futureY,
            future_grade: bundle.grade_names[gradeIndex], grade_probabilities: probabilities,
            future_in_frame: futureX >= 0 && futureX < Double(bundle.image_width) &&
                futureY >= 0 && futureY < Double(bundle.image_height)
        ))
        if detections.count >= maximumDetections { break }
    }
    return detections
}

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

struct Options {
    let command: String
    var values: [String: String] = [:]
    var flags: Set<String> = []
    init(_ arguments: [String]) throws {
        command = arguments.count > 1 ? arguments[1] : "help"
        let flagNames = ["--smoke", "--no-cbam", "--allow-smoke-checkpoint", "--cpu", "--verify-forward"]
        let valueNames = ["--data", "--output", "--architecture", "--epochs", "--seed", "--width",
                          "--learning-rate", "--batch-size", "--max-steps", "--checkpoint", "--input",
                          "--threshold", "--max-detections", "--nms-radius", "--image-size"]
        var index = 2
        while index < arguments.count {
            let key = arguments[index]
            if flagNames.contains(key) { flags.insert(key); index += 1; continue }
            guard valueNames.contains(key), index + 1 < arguments.count else {
                throw ForecastFailure("Unsupported option or missing value: \(key)")
            }
            values[key] = arguments[index + 1]
            index += 2
        }
        if let selected = values["--architecture"], selected != "early" {
            throw ForecastFailure("This independent project only implements early; architecture cannot be switched")
        }
    }
    func required(_ key: String) throws -> String {
        guard let value = values[key] else { throw ForecastFailure("Required: \(key)") }
        return value
    }
    func integer(_ key: String, default defaultValue: Int) throws -> Int {
        guard let value = Int(values[key] ?? String(defaultValue)) else { throw ForecastFailure("Invalid integer \(key)") }
        return value
    }
    func number(_ key: String, default defaultValue: Double) throws -> Double {
        guard let value = Double(values[key] ?? String(defaultValue)), value.isFinite else { throw ForecastFailure("Invalid number \(key)") }
        return value
    }
}

struct CheckpointInfo: Codable {
    let framework: String
    let architecture: String
    let width: Int
    let grade_names: [String]
    let use_cbam: Bool
    let seed: Int
    let training_steps: Int
    let epochs_completed: Int
    let training_samples: Int
    let validation_samples: Int
    let pipeline_smoke_only: Bool
    let preprocessing_signature: String
    let preprocessing_json: String
    let learning_rate: Double
    let batch_size: Int
    let weights: String
    let optimizer: String
    let note: String
}

struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
    }
}

func writeJSON<T: Encodable>(_ value: T, to url: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(value).write(to: url, options: .atomic)
}

func batch(_ manifests: [URL]) throws -> [MLXArray] {
    let samples = try manifests.map { try trainingArrays(manifest: $0).1 }
    return (0..<samples[0].count).map { index in concatenated(samples.map { $0[index] }, axis: 0) }
}

func saveCheckpoint(model: TDModel, optimizer: AdamW, info: CheckpointInfo, directory: URL, name: String) throws {
    let weights = directory.appendingPathComponent("\(name).safetensors")
    let optimizerURL = directory.appendingPathComponent("\(name)-optimizer.safetensors")
    try save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()),
             metadata: ["architecture": info.architecture, "training_steps": String(info.training_steps)], url: weights)
    try save(arrays: Dictionary(uniqueKeysWithValues: optimizer.state().flattened()), url: optimizerURL)
    try writeJSON(info, to: directory.appendingPathComponent("\(name).json"))
}

func train(_ options: Options) throws {
    let architecture = options.values["--architecture"] ?? "early"
    let seed = try options.integer("--seed", default: 1010)
    let width = try options.integer("--width", default: 32)
    let epochs = try options.integer("--epochs", default: 50)
    let batchSize = try options.integer("--batch-size", default: 2)
    let learningRate = try options.number("--learning-rate", default: 0.001)
    let maximumSteps = try options.integer("--max-steps", default: Int.max)
    let smoke = options.flags.contains("--smoke")
    guard architecture == "early", (1010...1100).contains(seed),
          width >= 4, width % 2 == 0, epochs > 0, batchSize > 0, learningRate > 0, maximumSteps > 0 else {
        throw ForecastFailure("Invalid architecture, seed [1010,1100], even width>=4, epochs, batch-size, learning-rate or max-steps")
    }
    let directory = URL(fileURLWithPath: try options.required("--data"), isDirectory: true)
    let trainDirectory = directory.appendingPathComponent("train")
    let validationDirectory = directory.appendingPathComponent("val")
    let training = try sampleManifests(in: trainDirectory)
    let validation = FileManager.default.fileExists(atPath: validationDirectory.path) ?
        try sampleManifests(in: validationDirectory) : []
    guard !training.isEmpty else { throw ForecastFailure("No prepared train/*/manifest.json files") }
    guard !validation.isEmpty || smoke else {
        throw ForecastFailure("No held-out val bundles. Download/prepare validation data for a real experiment; --smoke permits training-only pipeline checks.")
    }
    let manifests = training + validation
    let bundleMetadata = try manifests.map { try JSONDecoder().decode(InputBundle.self, from: Data(contentsOf: $0)) }
    guard let preprocessing = bundleMetadata.first?.preprocessing_signature,
          bundleMetadata.allSatisfy({ $0.preprocessing_signature == preprocessing }) else {
        throw ForecastFailure("Missing or inconsistent preprocessing signatures across prepared train/val samples. Re-run apple/prepare_input.py with identical settings.")
    }
    guard let preprocessingJSON = bundleMetadata.first?.preprocessing_json else {
        throw ForecastFailure("Prepared bundles must include preprocessing_json; re-run apple/prepare_input.py")
    }
    guard smoke || !bundleMetadata.contains(where: { $0.partial == true }) else {
        throw ForecastFailure("Prepared input is a partial/synthetic subset. Use --smoke for pipeline checks; prepare full train/val data for a formal run.")
    }
    let output = URL(fileURLWithPath: try options.required("--output"), isDirectory: true)
    guard !FileManager.default.fileExists(atPath: output.appendingPathComponent("last.json").path) else {
        throw ForecastFailure("Output run already contains a checkpoint; choose a new --output directory")
    }
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    MLXRandom.seed(UInt64(seed))
    var generator = SeededGenerator(state: UInt64(seed))
    let model = makeTDModel(architecture: architecture, width: width, useCBAM: !options.flags.contains("--no-cbam"))
    let parameterCount = model.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
    print("architecture=\(architecture) width=\(width) trainable_parameters=\(parameterCount)")
    let optimizer = AdamW(learningRate: Float(learningRate), weightDecay: 0.0001, biasCorrection: true)
    eval(model)
    let gradient = valueAndGrad(model: model, tdLoss)
    var steps = 0
    var bestValidation = Double.infinity
    var history: [[String: Double]] = []
    var stop = false
    for epoch in 1...epochs {
        model.train(true)
        var order = training
        order.shuffle(using: &generator)
        var trainingLoss = 0.0
        var batches = 0
        for start in stride(from: 0, to: order.count, by: batchSize) {
            let arrays = try batch(Array(order[start..<min(start + batchSize, order.count)]))
            let (losses, gradients) = gradient(model, arrays)
            let (clipped, _) = clipGradNorm(gradients: gradients, maxNorm: 5)
            optimizer.update(model: model, gradients: clipped)
            eval(model, optimizer, losses)
            let loss = Double(losses[0].item(Float.self))
            guard loss.isFinite else { throw ForecastFailure("Non-finite training loss at step \(steps)") }
            steps += 1; batches += 1; trainingLoss += loss
            print(String(format: "epoch=%d step=%d total=%.5f heat=%.5f offset=%.5f future=%.5f grade=%.5f",
                epoch, steps, loss, Double(losses[1].item(Float.self)), Double(losses[2].item(Float.self)),
                Double(losses[3].item(Float.self)), Double(losses[4].item(Float.self))))
            if steps >= maximumSteps { stop = true; break }
        }
        model.train(false)
        var validationLoss = 0.0
        for manifest in validation {
            let arrays = try trainingArrays(manifest: manifest).1
            let losses = tdLoss(model: model, arrays: arrays)
            eval(losses)
            let loss = Double(losses[0].item(Float.self))
            guard loss.isFinite else { throw ForecastFailure("Non-finite validation loss") }
            validationLoss += loss
        }
        validationLoss /= Double(max(validation.count, 1))
        var row: [String: Double] = ["epoch": Double(epoch), "training_steps": Double(steps),
                                    "train_loss": trainingLoss / Double(max(batches, 1))]
        if !validation.isEmpty { row["validation_loss"] = validationLoss }
        history.append(row)
        let info = CheckpointInfo(framework: "MLX Swift 0.33.0", architecture: architecture,
            width: width, grade_names: ["TD", "TS", "STS", "TY", "ET"], use_cbam: model.useCBAM,
            seed: seed, training_steps: steps, epochs_completed: epoch,
            training_samples: training.count, validation_samples: validation.count,
            pipeline_smoke_only: smoke || maximumSteps < Int.max,
            preprocessing_signature: preprocessing,
            preprocessing_json: preprocessingJSON, learning_rate: learningRate, batch_size: batchSize,
            weights: "last.safetensors", optimizer: "last-optimizer.safetensors",
            note: "Native Swift autodiff training; ET is a lifecycle state. Missing future labels are masked. Test data are never read by training. Same seed does not imply identical PyTorch/MLX RNG or numeric trajectories.")
        try saveCheckpoint(model: model, optimizer: optimizer, info: info, directory: output, name: "last")
        if !validation.isEmpty, validationLoss < bestValidation {
            bestValidation = validationLoss
            let bestInfo = CheckpointInfo(framework: info.framework, architecture: info.architecture,
                width: info.width, grade_names: info.grade_names, use_cbam: info.use_cbam, seed: info.seed,
                training_steps: info.training_steps, epochs_completed: info.epochs_completed,
                training_samples: info.training_samples, validation_samples: info.validation_samples,
                pipeline_smoke_only: info.pipeline_smoke_only,
                preprocessing_signature: info.preprocessing_signature,
                preprocessing_json: info.preprocessing_json, learning_rate: info.learning_rate, batch_size: info.batch_size,
                weights: "best.safetensors",
                optimizer: "best-optimizer.safetensors", note: info.note)
            try saveCheckpoint(model: model, optimizer: optimizer, info: bestInfo, directory: output, name: "best")
        }
        try writeJSON(history, to: output.appendingPathComponent("history.json"))
        print("Epoch \(epoch): train=\(row["train_loss"]!) validation=\(validation.isEmpty ? "unavailable" : String(validationLoss))")
        if stop { break }
    }
}

func predict(_ options: Options) throws {
    let checkpointURL = URL(fileURLWithPath: try options.required("--checkpoint"))
    let info = try JSONDecoder().decode(CheckpointInfo.self, from: Data(contentsOf: checkpointURL))
    guard info.architecture == "early" else { throw ForecastFailure("This project accepts only early checkpoints") }
    guard info.training_steps > 0 else { throw ForecastFailure("Checkpoint has no training updates") }
    if info.pipeline_smoke_only && !options.flags.contains("--allow-smoke-checkpoint") {
        throw ForecastFailure("Pipeline smoke checkpoint has no established accuracy. Explicit --allow-smoke-checkpoint is required for labeled demonstrations.")
    }
    let inputURL = URL(fileURLWithPath: try options.required("--input"))
    let (bundle, arrays) = try inputArrays(manifest: inputURL)
    guard bundle.grade_names == info.grade_names else { throw ForecastFailure("Checkpoint/input grade ordering differs") }
    guard bundle.preprocessing_signature == info.preprocessing_signature else {
        throw ForecastFailure("Input preprocessing differs from training: image size, normalization statistics, MW product order or mask threshold. Prepare input with the checkpoint's original settings.")
    }
    let model = makeTDModel(architecture: info.architecture, width: info.width,
                        gradeCount: info.grade_names.count, useCBAM: info.use_cbam)
    let weights = try loadArrays(url: checkpointURL.deletingLastPathComponent().appendingPathComponent(info.weights))
    model.update(parameters: ModuleParameters.unflattened(weights))
    model.train(false)
    let predictions = model(ir: arrays[0], mw: arrays[1], mask: arrays[2])
    eval(predictions)
    let threshold = try options.number("--threshold", default: 0.3)
    let maximum = try options.integer("--max-detections", default: 20)
    let radius = try options.number("--nms-radius", default: 0)
    guard threshold > 0 && threshold < 1 && maximum > 0 && radius >= 0 else { throw ForecastFailure("Invalid decoding parameters") }
    let detections = try decodeForecast(predictionProvider(predictions), bundle: bundle,
        threshold: threshold, maximumDetections: maximum, nmsRadiusPixels: radius)
    let result = ForecastResult(sample_id: bundle.sample_id,
        model: (info.pipeline_smoke_only ? "SMOKE_" : "") + "MLX_" + info.architecture,
        model_trained: true, lead_hours: 24, image_width: bundle.image_width, image_height: bundle.image_height,
        coordinate_convention: "Original image pixels: x rightward, y downward, top-left origin; future positions are not clipped.",
        visualization_note: info.pipeline_smoke_only ?
            "PIPELINE SMOKE ONLY; no forecasting-accuracy claim. Current observed IR background with forecast annotations." :
            "Current observed infrared background with T+24h center/grade annotations; not a forecast infrared observation.",
        grade_names: bundle.grade_names, detections: detections)
    let output = URL(fileURLWithPath: try options.required("--output"), isDirectory: true)
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    try writeJSON(result, to: output.appendingPathComponent("forecast.json"))
    try renderForecast(background: readFloats(bundle.current_ir, relativeTo: inputURL.deletingLastPathComponent()),
        width: bundle.image_width, height: bundle.image_height, result: result,
        output: output.appendingPathComponent("forecast.png"))
    print("Saved \(detections.count) native-MLX forecasts to \(output.path)")
}

do {
    let options = try Options(CommandLine.arguments)
    // Set the C++ default before creating any MLX resource. Device.cpu would
    // initialize the stream cache first and retain the old GPU default.
    if options.flags.contains("--cpu") { Device.setDefault(device: Device(.cpu)) }
    switch options.command {
    case "train": try train(options)
    case "predict": try predict(options)
    case "describe":
        let architecture = options.values["--architecture"] ?? "early"
        let width = try options.integer("--width", default: 32)
        guard architecture == "early", width >= 4, width % 2 == 0 else {
            throw ForecastFailure("Invalid architecture or width")
        }
        let model = makeTDModel(architecture: architecture, width: width, useCBAM: !options.flags.contains("--no-cbam"))
        let count = model.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
        print("architecture=\(architecture) width=\(width) trainable_parameters=\(count)")
        if options.flags.contains("--verify-forward") {
            let imageSize = try options.integer("--image-size", default: 640)
            guard imageSize >= 32, imageSize % 16 == 0 else { throw ForecastFailure("image-size must be >=32 and divisible by 16") }
            model.train(false)
            let outputs = model(ir: MLXArray.zeros([1, 7, imageSize, imageSize]),
                mw: MLXArray.zeros([1, 24, imageSize, imageSize]),
                mask: MLXArray.ones([1, 8, imageSize, imageSize]))
            eval(outputs)
            let names = ["current_heatmap_logits", "current_offset", "future_delta", "future_grade_logits"]
            for (name, output) in zip(names, outputs) {
                guard output.asArray(Float.self).allSatisfy(\.isFinite) else { throw ForecastFailure("Non-finite forward output: \(name)") }
                print("\(name) NCHW=\(output.transposed(0, 3, 1, 2).shape) finite=true")
            }
        }
    case "help", "--help":
        print("""
        td-mlx train --data BUNDLES --architecture early --output RUN_DIR
                     [--seed 1010] [--width 32] [--epochs 50] [--batch-size 2]
                     [--learning-rate 0.001] [--no-cbam] [--smoke --max-steps 2]
        td-mlx predict --checkpoint RUN_DIR/best.json --input BUNDLE/manifest.json
                       --output PREDICTION_DIR [--threshold 0.3] [--allow-smoke-checkpoint]
        td-mlx describe --architecture early [--width 32] [--verify-forward --image-size 640]
        --cpu selects a CPU device. Apple-silicon GPU is the normal MLX device.
        Data preparation: python apple/prepare_input.py --manifest ... --output ...
        Native MLX Swift training; no PyTorch weights/Core ML model are required.
        """)
    default: throw ForecastFailure("Unknown command \(options.command)")
    }
} catch {
    fputs("td-mlx: \(error.localizedDescription)\n", stderr)
    exit(1)
}

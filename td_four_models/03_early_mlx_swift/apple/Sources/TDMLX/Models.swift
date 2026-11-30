import Foundation
import MLX
import MLXNN
import MLXRandom

// MLX convolutions use NHWC. Data files and exported output maps use NCHW.
final class ConvBNReLU: Module {
    let conv: Conv2d
    let bn: BatchNorm
    init(_ input: Int, _ output: Int, kernel: Int = 3, stride: Int = 1) {
        conv = Conv2d(inputChannels: input, outputChannels: output, kernelSize: .init(kernel),
                      stride: .init(stride), padding: .init(kernel / 2), bias: false)
        bn = BatchNorm(featureCount: output, eps: 1e-5, momentum: 0.1)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { relu(bn(conv(x))) }
}

final class CBAM: Module {
    let reduce: Conv2d
    let expand: Conv2d
    let spatial: Conv2d
    init(channels: Int) {
        reduce = Conv2d(inputChannels: channels, outputChannels: max(1, channels / 16), kernelSize: 1, bias: false)
        expand = Conv2d(inputChannels: max(1, channels / 16), outputChannels: channels, kernelSize: 1, bias: false)
        spatial = Conv2d(inputChannels: 2, outputChannels: 1, kernelSize: 7, padding: 3, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let pooledMean = mean(x, axes: [1, 2], keepDims: true)
        let pooledMax = max(x, axes: [1, 2], keepDims: true)
        let weights = sigmoid(expand(relu(reduce(pooledMean))) + expand(relu(reduce(pooledMax))))
        let attended = x * weights
        let descriptors = concatenated([
            mean(attended, axis: -1, keepDims: true),
            max(attended, axis: -1, keepDims: true),
        ], axis: -1)
        return attended * sigmoid(spatial(descriptors))
    }
}

final class ResidualBlock: Module {
    let first: ConvBNReLU
    let second: Conv2d
    let secondNorm: BatchNorm
    let shortcut: Conv2d?
    let shortcutNorm: BatchNorm?
    let attention: CBAM?
    init(_ input: Int, _ output: Int, stride: Int = 1, cbam: Bool = false) {
        first = ConvBNReLU(input, output, stride: stride)
        second = Conv2d(inputChannels: output, outputChannels: output, kernelSize: 3, padding: 1, bias: false)
        secondNorm = BatchNorm(featureCount: output, eps: 1e-5, momentum: 0.1)
        if stride != 1 || input != output {
            shortcut = Conv2d(inputChannels: input, outputChannels: output, kernelSize: 1, stride: .init(stride), bias: false)
            shortcutNorm = BatchNorm(featureCount: output, eps: 1e-5, momentum: 0.1)
        } else { shortcut = nil; shortcutNorm = nil }
        attention = cbam ? CBAM(channels: output) : nil
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var transformed = secondNorm(second(first(x)))
        if let attention { transformed = attention(transformed) }
        let skip: MLXArray
        if let shortcut, let shortcutNorm { skip = shortcutNorm(shortcut(x)) } else { skip = x }
        return relu(transformed + skip)
    }
}

final class ShallowEncoder: Module {
    let stem: ConvBNReLU
    let block: ResidualBlock
    init(input: Int, stemWidth: Int, output: Int) {
        stem = ConvBNReLU(input, stemWidth, stride: 2)
        block = ResidualBlock(stemWidth, output, stride: 2)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { block(stem(x)) }
}

final class PredictionHead: Module {
    let hidden: Conv2d
    let output: Conv2d
    init(input: Int, width: Int, output: Int) {
        hidden = Conv2d(inputChannels: input, outputChannels: width, kernelSize: 3, padding: 1)
        self.output = Conv2d(inputChannels: width, outputChannels: output, kernelSize: 1)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { output(relu(hidden(x))) }
}

// Shared interface and utilities only. Each concrete architecture owns its
// actual layers, constructor and full forward pass in a separate source file.
class TDModel: Module {
    let architecture: String
    let width: Int
    let gradeCount: Int
    let useCBAM: Bool

    init(architecture: String, width: Int, gradeCount: Int, useCBAM: Bool) {
        precondition(width >= 4 && width % 2 == 0 && gradeCount >= 2)
        self.architecture = architecture
        self.width = width
        self.gradeCount = gradeCount
        self.useCBAM = useCBAM
        super.init()
    }

    func initializeWeights() {
        // Same distribution and property traversal order as the original model.
        // MLX reflection traverses subclasses without adding a superclass prefix.
        let initialized = parameters().flattened().map { key, value -> (String, MLXArray) in
            if key == "heatmapHead.output.bias" { return (key, MLXArray.full(value.shape, values: MLXArray(Float(-2.19)))) }
            if key.hasSuffix("weight"), value.ndim == 4 {
                let fanOut = Float(value.dim(0) * value.dim(1) * value.dim(2))
                return (key, MLXRandom.normal(value.shape) * sqrt(2 / fanOut))
            }
            if key.hasSuffix("bias") { return (key, MLXArray.zeros(like: value)) }
            return (key, value)
        }
        update(parameters: ModuleParameters.unflattened(initialized))
    }

    func prepareInputs(ir: MLXArray, mw: MLXArray, mask: MLXArray)
        -> (ir: MLXArray, mw: MLXArray, validity: MLXArray) {
        precondition(ir.ndim == 4 && ir.dim(1) == 7 && mw.dim(1) == 24 && mask.dim(1) == 8)
        precondition(ir.dim(2) % 16 == 0 && ir.dim(3) % 16 == 0)
        let ir = ir.transposed(0, 2, 3, 1)
        let mw = mw.transposed(0, 2, 3, 1)
        let validity = clip(mask.transposed(0, 2, 3, 1), min: 0, max: 1)
        let rgbMask = broadcast(validity.expandedDimensions(axis: -1),
            to: validity.shape + [3]).reshaped(mw.shape)
        let maskedMW = which(rgbMask .> 0, mw * rgbMask, MLXArray.zeros(like: mw))
        return (ir, maskedMW, validity)
    }

    func callAsFunction(ir: MLXArray, mw: MLXArray, mask: MLXArray) -> [MLXArray] {
        preconditionFailure("Instantiate EarlyFusionModel or DualFusionModel")
    }
}

func makeTDModel(architecture: String = "early", width: Int = 32, gradeCount: Int = 5,
                 useCBAM: Bool = true) -> TDModel {
    precondition(architecture == "early", "This independent project only implements early")
    return EarlyFusionModel(width: width, gradeCount: gradeCount, useCBAM: useCBAM)
}

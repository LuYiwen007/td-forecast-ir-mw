import MLX
import MLXNN

/// Architecture 2: separate IR/MW shallow CNNs, then fuse /4 feature maps.
/// Both branch constructors and the full forward pass are defined in this file.
final class DualFusionModel: TDModel {
    let irEncoder: ShallowEncoder
    let mwEncoder: ShallowEncoder
    let modalityFusion: ConvBNReLU
    let stage2: ResidualBlock
    let stage3: ResidualBlock
    let shallowLateral: ConvBNReLU
    let deepLateral: ConvBNReLU
    let spatialFusion: ConvBNReLU
    let heatmapHead: PredictionHead
    let offsetHead: PredictionHead
    let contextProjection: Conv2d
    let futureDeltaHead: PredictionHead
    let futureGradeHead: PredictionHead
    let upsample: Upsample

    init(width: Int = 32, gradeCount: Int = 5, useCBAM: Bool = true) {
        precondition(width >= 4 && width % 2 == 0 && gradeCount >= 2)
        irEncoder = ShallowEncoder(input: 7, stemWidth: width / 2, output: width)
        mwEncoder = ShallowEncoder(input: 24, stemWidth: width / 2, output: width)
        modalityFusion = ConvBNReLU(width * 2, width * 2, kernel: 1)
        stage2 = ResidualBlock(width * 2, width * 4, stride: 2)
        stage3 = ResidualBlock(width * 4, width * 8, stride: 2, cbam: useCBAM)
        shallowLateral = ConvBNReLU(width * 2, width * 2, kernel: 1)
        deepLateral = ConvBNReLU(width * 8, width * 2, kernel: 1)
        spatialFusion = ConvBNReLU(width * 2, width * 2)
        heatmapHead = PredictionHead(input: width * 2, width: width * 2, output: 1)
        offsetHead = PredictionHead(input: width * 2, width: width * 2, output: 2)
        contextProjection = Conv2d(inputChannels: width * 8 + 8, outputChannels: width * 2, kernelSize: 1)
        futureDeltaHead = PredictionHead(input: width * 4 + 2, width: width * 2, output: 2)
        futureGradeHead = PredictionHead(input: width * 4 + 2, width: width * 2, output: gradeCount)
        upsample = Upsample(scaleFactor: 4.0, mode: .linear(alignCorners: false))
        super.init(architecture: "dual", width: width, gradeCount: gradeCount, useCBAM: useCBAM)
        initializeWeights()
    }

    // Inputs NCHW; internal convolution and output maps NHWC.
    override func callAsFunction(ir: MLXArray, mw: MLXArray, mask: MLXArray) -> [MLXArray] {
        let input = prepareInputs(ir: ir, mw: mw, mask: mask)
        let irFeatures = irEncoder(input.ir)
        let mwFeatures = mwEncoder(input.mw)
        let shallow = modalityFusion(concatenated([irFeatures, mwFeatures], axis: -1))
        let deep = stage3(stage2(shallow))
        let spatial = spatialFusion(shallowLateral(shallow) + upsample(deepLateral(deep)))
        let coverage = mean(input.validity, axes: [1, 2], keepDims: true)
        let context = relu(contextProjection(concatenated([
            mean(deep, axes: [1, 2], keepDims: true), coverage], axis: -1)))
        let n = spatial.dim(0), h = spatial.dim(1), w = spatial.dim(2)
        let contextMap = broadcast(context, to: [n, h, w, width * 2])
        let x = broadcast(MLXArray.linspace(0, 1, count: w).reshaped(1, 1, w, 1), to: [n, h, w, 1])
        let y = broadcast(MLXArray.linspace(0, 1, count: h).reshaped(1, h, 1, 1), to: [n, h, w, 1])
        let future = concatenated([spatial, contextMap, x, y], axis: -1)
        return [heatmapHead(spatial), sigmoid(offsetHead(spatial)),
                futureDeltaHead(future), futureGradeHead(future)]
    }
}

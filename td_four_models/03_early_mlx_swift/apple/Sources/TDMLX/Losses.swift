import MLX
import MLXNN

// args: ir, mw, mask, heatmap, offset, delta, grade, centerMask, positionMask, gradeMask
func tdLoss(model: TDModel, arrays a: [MLXArray]) -> [MLXArray] {
    let output = model(ir: a[0], mw: a[1], mask: a[2])
    let heat = a[3]
    let centers = a[7]
    let position = a[8] * centers
    let gradeMask = a[9] * centers
    let p = clip(sigmoid(output[0]), min: 1e-4, max: 1 - 1e-4)
    let positives = (heat .== 1).asType(.float32)
    let negatives = (heat .< 1).asType(.float32)
    let positiveLoss = -log(p) * square(1 - p) * positives
    let negativeLoss = -log(1 - p) * square(p) * pow(1 - heat, 4) * negatives
    let heatLoss = sum(positiveLoss + negativeLoss) / maximum(sum(positives), 1)

    let offsetPrediction = which(centers .> 0, output[1], MLXArray.zeros(like: output[1]))
    let offsetTarget = which(centers .> 0, a[4], MLXArray.zeros(like: a[4]))
    let offsetLoss = sum(abs(offsetPrediction - offsetTarget)) / maximum(sum(centers), 1)
    let positionPrediction = which(position .> 0, output[2], MLXArray.zeros(like: output[2]))
    let positionTarget = which(position .> 0, a[5], MLXArray.zeros(like: a[5]))
    let distance = abs(positionPrediction - positionTarget)
    let beta: Float = 0.05
    let smooth = which(distance .< beta, square(distance) * (0.5 / beta), distance - 0.5 * beta)
    let positionLoss = sum(smooth) / maximum(sum(position), 1)

    let validGrades = gradeMask.squeezed(axis: -1)
    let labels = which(validGrades .> 0, a[6], MLXArray.zeros(like: a[6])).asType(.int32)
    let gradeError = crossEntropy(logits: output[3], targets: labels, reduction: .none)
    let gradeLoss = sum(gradeError * validGrades) / maximum(sum(validGrades), 1)
    let total = heatLoss + offsetLoss + 10 * positionLoss + gradeLoss
    return [total, heatLoss, offsetLoss, positionLoss, gradeLoss]
}

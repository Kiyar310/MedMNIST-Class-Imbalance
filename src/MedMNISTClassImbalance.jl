module MedMNISTClassImbalance

include("ModelPrep.jl")
include("cnn.jl")
include("Training.jl")
include("Evaluation.jl")
include("Sampling.jl")


export prepare_images
export prepare_labels
export class_distribution
export load_breastmnist
export make_data_loaders
export build_cnn
export class_weights
export weighted_loss
export f1_score
export evaluate
export train!
export collect_predictions
export confusion_matrix
export classification_metrics
export evaluate_baseline
export train_baseline!
export myTestFunction
export oversample_training_data
export undersample_training_data
export make_sampling_data_loaders

"""
myTestFunction()

A function that returns `"test"`.
"""
myTestFunction() = "test"
myTestFunction(::Int) = 5

end

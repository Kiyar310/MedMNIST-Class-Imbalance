using Test
using Flux
using MedMNISTClassImbalance

@testset "MedMNISTClassImbalance" begin
    @test myTestFunction() == "test"
    @test 1 == 1

    model = build_cnn()
    x = rand(Float32, 64, 64, 1, 8)
    y = model(x)

    @test size(y) == (2, 8)

    preds = [0, 0, 1, 1]
    labels = [0, 1, 1, 0]

    cm = confusion_matrix(preds, labels)
    @test cm == [1 1; 1 1]

    metrics = classification_metrics(preds, labels)
    @test metrics.accuracy == 0.5
    @test metrics.precision == 0.5
    @test metrics.recall == 0.5
    @test metrics.f1 == 0.5

    @test evaluate_baseline isa Function
    @test train_baseline! isa Function

    @test oversample_training_data isa Function
    @test undersample_training_data isa Function
    @test make_sampling_data_loaders isa Function
end
@testset "sampling methods" begin
    trainx = rand(Float32, 64, 64, 1, 6)
    trainy = Flux.onehotbatch([0, 0, 1, 1, 1, 1], 0:1)

    dummy_data = (
        train = (x = trainx, y = trainy),
        val = (x = trainx, y = trainy),
        test = (x = trainx, y = trainy),
        raw_labels = (
            train = [0, 0, 1, 1, 1, 1],
            val = [0, 0, 1, 1, 1, 1],
            test = [0, 0, 1, 1, 1, 1]
        )
    )

    oversampled = oversample_training_data(dummy_data)
    oversampled_distribution = class_distribution(oversampled.raw_labels.train)

    @test oversampled_distribution.malignant == 4
    @test oversampled_distribution.benign == 4
    @test size(oversampled.train.x, 4) == 8
    @test size(oversampled.train.y, 2) == 8

    undersampled = undersample_training_data(dummy_data)
    undersampled_distribution = class_distribution(undersampled.raw_labels.train)

    @test undersampled_distribution.malignant == 2
    @test undersampled_distribution.benign == 2
    @test size(undersampled.train.x, 4) == 4
    @test size(undersampled.train.y, 2) == 4
end

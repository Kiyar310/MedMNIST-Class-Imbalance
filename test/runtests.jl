using Test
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

using Test
using MedMNISTClassImbalance

@testset "MedMNISTClassImbalance" begin
    @test myTestFunction() == "test"
    @test 1 == 1

    model = build_cnn()
    x = rand(Float32, 64, 64, 1, 8)
    y = model(x)

    @test size(y) == (2, 8)
    @test train_baseline! isa Function
end

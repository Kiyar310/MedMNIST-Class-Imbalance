include("../src/MedMNISTClassImbalance.jl")
using .MedMNISTClassImbalance
using Printf

function print_results(results)
    cm = results.confusion_matrix

    println()
    println("Weighted Loss Results")
    println()
    println("Confusion matrix:")
    @printf("[%4d %4d\n", cm[1, 1], cm[1, 2])
    @printf(" %4d %4d]\n", cm[2, 1], cm[2, 2])
    println()

    @printf("loss = %.4f\n", results.loss)
    @printf("accuracy = %.4f\n", results.accuracy)
    @printf("precision = %.4f\n", results.precision)
    @printf("recall = %.4f\n", results.recall)
    @printf("f1 = %.4f\n", results.f1)
    @printf("false_positive_rate = %.4f\n", results.false_positive_rate)
    @printf("false_negative_rate = %.4f\n", results.false_negative_rate)
end

data = load_breastmnist()

train_loader, val_loader, test_loader = make_data_loaders(data)

weights = Float32[3.0, 1.0]
println("Class weights: ", weights)

model = build_cnn()

train!(model, train_loader, val_loader, weights; epochs=10, lr=1e-3)

results = evaluate_baseline(model, test_loader)

print_results(results)

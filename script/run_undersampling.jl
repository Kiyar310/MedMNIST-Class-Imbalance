include("../src/MedMNISTClassImbalance.jl")
using .MedMNISTClassImbalance
using Printf

function print_results(title, results)
    cm = results.confusion_matrix

    println()
    println(title)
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
sampled_data = undersample_training_data(data)

println("Original training distribution: ", class_distribution(data.raw_labels.train))
println("Undersampled training distribution: ", class_distribution(sampled_data.raw_labels.train))

train_loader, val_loader, test_loader = make_sampling_data_loaders(sampled_data)

model = build_cnn()

train_baseline!(model, train_loader; epochs=10)

results = evaluate_baseline(model, test_loader)
print_results("Undersampling Results", results)
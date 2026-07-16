include("../src/MedMNISTClassImbalance.jl")
using .MedMNISTClassImbalance
using Printf

function print_table(results)
    println()
    println("Model Comparison")
    println()
    @printf("%-16s %8s %10s %8s %8s %8s %8s\n",
        "Method", "Accuracy", "Precision", "Recall", "F1", "FPR", "FNR")
    println("-" ^ 76)

    for (name, result) in results
        @printf("%-16s %8.4f %10.4f %8.4f %8.4f %8.4f %8.4f\n",
            name,
            result.accuracy,
            result.precision,
            result.recall,
            result.f1,
            result.false_positive_rate,
            result.false_negative_rate)
    end
end

function print_confusion_matrix(name, result)
    cm = result.confusion_matrix

    println()
    println(name, " confusion matrix:")
    @printf("[%4d %4d\n", cm[1, 1], cm[1, 2])
    @printf(" %4d %4d]\n", cm[2, 1], cm[2, 2])
end

function run_baseline_experiment(data)
    train_loader, val_loader, test_loader = make_data_loaders(data)
    model = build_cnn()

    train_baseline!(model, train_loader; epochs=10)

    return evaluate_baseline(model, test_loader)
end

function run_weighted_experiment(data)
    train_loader, val_loader, test_loader = make_data_loaders(data)
    model = build_cnn()

    weights = Float32[3.0, 1.0]
    train!(model, train_loader, val_loader, weights; epochs=10)

    return evaluate_baseline(model, test_loader)
end

function run_oversampling_experiment(data)
    sampled_data = oversample_training_data(data)
    train_loader, val_loader, test_loader = make_sampling_data_loaders(sampled_data)
    model = build_cnn()

    train_baseline!(model, train_loader; epochs=10)

    return evaluate_baseline(model, test_loader)
end

function run_undersampling_experiment(data)
    sampled_data = undersample_training_data(data)
    train_loader, val_loader, test_loader = make_sampling_data_loaders(sampled_data)
    model = build_cnn()

    train_baseline!(model, train_loader; epochs=10)

    return evaluate_baseline(model, test_loader)
end

data = load_breastmnist()

println("Original training distribution: ", class_distribution(data.raw_labels.train))

results = [
    "Baseline" => run_baseline_experiment(data),
    "Weighted Loss" => run_weighted_experiment(data),
    "Oversampling" => run_oversampling_experiment(data),
    "Undersampling" => run_undersampling_experiment(data),
]

print_table(results)

for (name, result) in results
    print_confusion_matrix(name, result)
end
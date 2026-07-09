using Flux
using Flux: logitcrossentropy, onecold
using Statistics: mean

"""
    class_weights(raw_labels)

Computes inverse-frequency class weights for the loss function.
Minority class gets a higher weight, so its errors are penalized more.
"""
function class_weights(raw_labels)
    n0 = sum(raw_labels .== 0)   # malignant
    n1 = sum(raw_labels .== 1)   # benign
    total = length(raw_labels)
    w0 = total / (2 * n0)
    w1 = total / (2 * n1)
    return Float32[w0, w1]
end

"""
    weighted_loss(model, x, y, weights)

Weighted logit cross-entropy loss. `weights` is a length-2 vector
[weight_malignant, weight_benign], applied per class.
"""
function weighted_loss(model, x, y, weights)
    ŷ = model(x)
    losses = .-sum(y .* Flux.logsoftmax(ŷ; dims=1); dims=1)
    sample_weights = sum(weights .* y; dims=1)
    return mean(sample_weights .* losses)
end

"""
    f1_score(preds, labels; positive_class=0)

Computes precision, recall and F1 for the given positive class
(default: 0 = malignant, the minority/clinically important class).
`preds` and `labels` are plain 0/1 vectors (not one-hot).
"""
function f1_score(preds, labels; positive_class=0)
    tp = sum((preds .== positive_class) .& (labels .== positive_class))
    fp = sum((preds .== positive_class) .& (labels .!= positive_class))
    fn = sum((preds .!= positive_class) .& (labels .== positive_class))

    precision = tp == 0 ? 0.0 : tp / (tp + fp)
    recall    = tp == 0 ? 0.0 : tp / (tp + fn)
    f1        = (precision + recall) == 0 ? 0.0 : 2 * precision * recall / (precision + recall)

    return (precision = precision, recall = recall, f1 = f1)
end

"""
    evaluate(model, loader)

Runs the model over an entire DataLoader and returns loss, accuracy
and F1 (malignant = positive class).
"""
function evaluate(model, loader)
    total_loss = 0.0
    total_count = 0
    all_preds = Int[]
    all_labels = Int[]

    for (x, y) in loader
        ŷ = model(x)
        total_loss += logitcrossentropy(ŷ, y) * size(x, 4)
        total_count += size(x, 4)

        append!(all_preds, onecold(ŷ, 0:1))
        append!(all_labels, onecold(y, 0:1))
    end

    avg_loss = total_loss / total_count
    accuracy = sum(all_preds .== all_labels) / total_count
    metrics = f1_score(all_preds, all_labels)

    return (loss = avg_loss, accuracy = accuracy,
            precision = metrics.precision, recall = metrics.recall, f1 = metrics.f1)
end

"""
    train!(model, train_loader, val_loader, weights; epochs=20, lr=1e-3)

Trains `model` with weighted cross-entropy using Adam, printing
train/val loss and F1 per epoch.
"""
function train!(model, train_loader, val_loader, weights; epochs=20, lr=1e-3)
    opt_state = Flux.setup(Adam(lr), model)

    for epoch in 1:epochs
        for (x, y) in train_loader
            grads = Flux.gradient(m -> weighted_loss(m, x, y, weights), model)
            Flux.update!(opt_state, model, grads[1])
        end

        train_metrics = evaluate(model, train_loader)
        val_metrics = evaluate(model, val_loader)

        println("Epoch $epoch | train loss: $(round(train_metrics.loss, digits=4)) " *
                "| val loss: $(round(val_metrics.loss, digits=4)) " *
                "| val acc: $(round(val_metrics.accuracy, digits=4)) " *
                "| val F1: $(round(val_metrics.f1, digits=4))")
    end

    return model
end

"""
    train_baseline!(model, train_loader; epochs=5, learning_rate=1e-3)

Train the baseline CNN with standard unweighted logit cross-entropy.
Returns the average training loss for each epoch.
"""
function train_baseline!(model, train_loader; epochs=5, learning_rate=1e-3)
    optimizer = Adam(learning_rate)
    optimizer_state = Flux.setup(optimizer, model)

    epoch_losses = Float32[]

    for epoch in 1:epochs
        batch_losses = Float32[]

        for (x, y) in train_loader
            loss, grads = Flux.withgradient(model) do m
                ŷ = m(x)
                logitcrossentropy(ŷ, y)
            end

            Flux.update!(optimizer_state, model, grads[1])
            push!(batch_losses, Float32(loss))
        end

        avg_loss = sum(batch_losses) / length(batch_losses)
        push!(epoch_losses, avg_loss)

        println("Epoch $epoch/$epochs - baseline loss: $avg_loss")
    end

    return epoch_losses
end
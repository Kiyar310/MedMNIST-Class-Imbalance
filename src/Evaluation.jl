using Flux: logitcrossentropy, onecold

"""
    collect_predictions(model, loader)

Run the model on a DataLoader and return predicted labels and true labels as integer vectors.
"""
function collect_predictions(model, loader)
    preds = Int[]
    labels = Int[]

    for (x, y) in loader
        logits = model(x)
        append!(preds, onecold(logits, 0:1))
        append!(labels, onecold(y, 0:1))
    end

    return preds, labels
end

"""
    confusion_matrix(preds, labels; positive_class=0)

Compute the binary confusion matrix for the selected positive class.
Rows are actual labels, columns are predicted labels:

[TP FN;
 FP TN]
"""
function confusion_matrix(preds, labels; positive_class=0)
    negative_class = positive_class == 0 ? 1 : 0

    tp = sum((labels .== positive_class) .& (preds .== positive_class))
    fn = sum((labels .== positive_class) .& (preds .== negative_class))
    fp = sum((labels .== negative_class) .& (preds .== positive_class))
    tn = sum((labels .== negative_class) .& (preds .== negative_class))

    return [tp fn; fp tn]
end

"""
    classification_metrics(preds, labels; positive_class=0)

Compute accuracy, precision, recall, F1-score, false positive rate,
and false negative rate from predicted and true labels.
"""
function classification_metrics(preds, labels; positive_class=0)
    cm = confusion_matrix(preds, labels; positive_class=positive_class)

    tp = cm[1, 1]
    fn = cm[1, 2]
    fp = cm[2, 1]
    tn = cm[2, 2]

    total = tp + fn + fp + tn

    accuracy = total == 0 ? 0.0 : (tp + tn) / total
    precision = (tp + fp) == 0 ? 0.0 : tp / (tp + fp)
    recall = (tp + fn) == 0 ? 0.0 : tp / (tp + fn)
    f1 = (precision + recall) == 0 ? 0.0 : 2 * precision * recall / (precision + recall)

    false_positive_rate = (fp + tn) == 0 ? 0.0 : fp / (fp + tn)
    false_negative_rate = (fn + tp) == 0 ? 0.0 : fn / (fn + tp)

    return (
        confusion_matrix = cm,
        accuracy = accuracy,
        precision = precision,
        recall = recall,
        f1 = f1,
        false_positive_rate = false_positive_rate,
        false_negative_rate = false_negative_rate,
        true_positive = tp,
        false_negative = fn,
        false_positive = fp,
        true_negative = tn,
    )
end

"""
    evaluate_baseline(model, loader)

Evaluate a trained baseline model on a DataLoader and return loss plus
classification metrics.
"""
function evaluate_baseline(model, loader)
    total_loss = 0.0
    total_count = 0

    preds = Int[]
    labels = Int[]

    for (x, y) in loader
        logits = model(x)
        batch_size = size(y, 2)

        total_loss += logitcrossentropy(logits, y) * batch_size
        total_count += batch_size

        append!(preds, onecold(logits, 0:1))
        append!(labels, onecold(y, 0:1))
    end

    metrics = classification_metrics(preds, labels; positive_class=0)

    return (
        loss = total_loss / total_count,
        confusion_matrix = metrics.confusion_matrix,
        accuracy = metrics.accuracy,
        precision = metrics.precision,
        recall = metrics.recall,
        f1 = metrics.f1,
        false_positive_rate = metrics.false_positive_rate,
        false_negative_rate = metrics.false_negative_rate,
        true_positive = metrics.true_positive,
        false_negative = metrics.false_negative,
        false_positive = metrics.false_positive,
        true_negative = metrics.true_negative,
    )
end
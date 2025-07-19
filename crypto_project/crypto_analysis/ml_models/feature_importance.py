import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score


def permutation_importance_pytorch(
    model, X_val, y_val, feature_names, device=None, n_repeats=3, batch_size=128
):
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    X_val = np.array(X_val)
    y_val = np.array(y_val)
    base_preds = []
    with torch.no_grad():
        for i in range(0, len(X_val), batch_size):
            X_batch = torch.tensor(X_val[i : i + batch_size], dtype=torch.float32).to(
                device
            )
            logits = model(X_batch).cpu().numpy()
            if logits.ndim > 1:
                preds = np.argmax(logits, axis=1)
            else:
                preds = logits.astype(int)
            base_preds.append(preds)
    base_preds = np.concatenate(base_preds)
    base_f1 = f1_score(
        y_val.flatten().astype(int), base_preds.astype(int), average="weighted"
    )
    importances = []
    for i, feat in enumerate(feature_names):
        f1s = []
        for _ in range(n_repeats):
            X_shuffled = X_val.copy()
            np.random.shuffle(X_shuffled[:, i])
            preds = []
            with torch.no_grad():
                for j in range(0, len(X_shuffled), batch_size):
                    X_batch = torch.tensor(
                        X_shuffled[j : j + batch_size], dtype=torch.float32
                    ).to(device)
                    logits = model(X_batch).cpu().numpy()
                    if logits.ndim > 1:
                        pred = np.argmax(logits, axis=1)
                    else:
                        pred = logits.astype(int)
                    preds.append(pred)
            preds = np.concatenate(preds)
            f1 = f1_score(
                y_val.flatten().astype(int), preds.astype(int), average="weighted"
            )
            f1s.append(f1)
        importances.append(base_f1 - np.mean(f1s))
    importances = np.array(importances)
    indices = np.argsort(importances)[::-1]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    plt.figure(figsize=(10, max(4, len(feature_names) // 2)))
    sns.barplot(x=top_importances, y=top_features, orient="h")
    plt.title("Permutation Importance (PyTorch model, F1-score drop)")
    plt.xlabel("Decrease in F1-score after shuffling")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()
    return dict(zip(top_features, top_importances))


def plot_attention_weights(
    attn_weights, example_indices=None, seq_len=None, save_path=None
):
    import matplotlib.pyplot as plt
    import seaborn as sns

    if isinstance(attn_weights, torch.Tensor):
        attn_weights = attn_weights.cpu().numpy()
    if example_indices is None:
        example_indices = list(range(min(10, attn_weights.shape[0])))
    if seq_len is None:
        seq_len = attn_weights.shape[1]
    data = attn_weights[example_indices, :seq_len]
    yticklabels = [str(idx) for idx in example_indices]
    plt.figure(figsize=(seq_len // 2, len(example_indices)))
    sns.heatmap(
        data, cmap="viridis", cbar=True, xticklabels=True, yticklabels=yticklabels
    )
    plt.xlabel("Временной шаг")
    plt.ylabel("Пример")
    plt.title("Attention Weights (GRU_attention)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"График attention weights сохранён в {save_path}")
    plt.show()


def plot_stacking_meta_weights(meta_model, base_model_names, save_path=None):
    import matplotlib.pyplot as plt
    import seaborn as sns

    if not hasattr(meta_model, "coef_"):
        raise ValueError(
            "Мета-модель не имеет атрибута coef_ (поддерживаются только линейные модели)"
        )
    coefs = (
        meta_model.coef_.flatten()
        if hasattr(meta_model.coef_, "flatten")
        else meta_model.coef_
    )
    plt.figure(figsize=(8, 4))
    sns.barplot(x=base_model_names, y=coefs)
    plt.title("Веса base learners в stacking-модели")
    plt.xlabel("Base learner")
    plt.ylabel("Коэффициент (вес)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"График весов stacking сохранён в {save_path}")
    plt.show()

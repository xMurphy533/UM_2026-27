import numpy as np
import matplotlib.pyplot as plt

def plot_svc_boundary(
    X,
    y,
    model,
    title
):
    x_min = (
        X[:, 0].min() - 0.6
    )
    x_max = (
        X[:, 0].max() + 0.6
    )

    y_min = (
        X[:, 1].min() - 0.6
    )
    y_max = (
        X[:, 1].max() + 0.6
    )

    xx, yy = np.meshgrid(
        np.linspace(
            x_min,
            x_max,
            300
        ),
        np.linspace(
            y_min,
            y_max,
            300
        )
    )

    grid = np.column_stack([
        xx.ravel(),
        yy.ravel()
    ])

    Z = model.decision_function(
        grid
    )

    Z = Z.reshape(
        xx.shape
    )

    plt.figure(
        figsize=(8, 6)
    )

    for class_id in [-1, 1]:
        mask = y == class_id

        plt.scatter(
            X[mask, 0],
            X[mask, 1],
            label=f"klasa {class_id}"
        )

    plt.contour(
        xx,
        yy,
        Z,
        levels=[-1, 0, 1],
        linestyles=[
            "--",
            "-",
            "--"
        ]
    )

    plt.scatter(
        model.support_vectors_[:, 0],
        model.support_vectors_[:, 1],
        s=130,
        facecolors="none",
        label="support vectors"
    )

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(title)
    plt.legend()
    plt.grid()
    plt.show()

def plot_linear_model(X, y, model, title):
    plt.figure(figsize=(8, 6))

    for class_id in [-1, 1]:
        mask = y == class_id
        plt.scatter(
            X[mask, 0],
            X[mask, 1],
            label=f"klasa {class_id}"
        )

    w = np.asarray(model.w, dtype=float).ravel()
    b = float(np.asarray(model.b).item())

    pad = 0.8
    x_min, x_max = X[:, 0].min() - pad, X[:, 0].max() + pad
    y_min, y_max = X[:, 1].min() - pad, X[:, 1].max() + pad
    x_axis = np.linspace(x_min, x_max, 300)

    if abs(w[1]) > 1e-12:
        boundary = -(w[0] * x_axis + b) / w[1]
        margin_plus = -(w[0] * x_axis + b - 1.0) / w[1]
        margin_minus = -(w[0] * x_axis + b + 1.0) / w[1]

        plt.plot(x_axis, boundary, label="granica")
        plt.plot(x_axis, margin_plus, linestyle="--", label="margines +1")
        plt.plot(x_axis, margin_minus, linestyle="--", label="margines -1")

        # Informacja w tytule/konsoli, jeśli marginesy są poza zakresem osi Y
        if margin_plus.max() < y_min or margin_plus.min() > y_max:
            print(f"[{title}] margines +1 poza ylim ({margin_plus.min():.1f} .. {margin_plus.max():.1f})")
        if margin_minus.max() < y_min or margin_minus.min() > y_max:
            print(f"[{title}] margines -1 poza ylim ({margin_minus.min():.1f} .. {margin_minus.max():.1f})")
    else:
        x_bound = -b / w[0]
        plt.axvline(x_bound, label="granica")

    if (
        hasattr(model, "support_vectors_")
        and model.support_vectors_ is not None
        and len(model.support_vectors_) > 0
    ):
        plt.scatter(
            model.support_vectors_[:, 0],
            model.support_vectors_[:, 1],
            s=160,
            facecolors="none",
            edgecolors="k",
            label="punkty na / wewnątrz marginesu"
        )

    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(title)
    plt.legend()
    plt.grid()
    plt.show()

def porownanie_svm(ax, X, y, w, b, title):
    ax.scatter(X[y == -1, 0], X[y == -1, 1], label="klasa -1")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], label="klasa 1")

    x = np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 200)
    ax.plot(x, (-w[0] * x - b) / w[1], label="granica")
    ax.plot(x, (-w[0] * x - b + 1) / w[1], "--", label="margines +1")
    ax.plot(x, (-w[0] * x - b - 1) / w[1], "--", label="margines -1")

    ax.set_ylim(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5)
    ax.set_xlabel("x1")
    ax.set_title(title)
    ax.grid(True)
    ax.legend()

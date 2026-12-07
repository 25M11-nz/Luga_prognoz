from flask import Flask, render_template, request, jsonify
import numpy as np
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# ================== МОДЕЛИ ==================
# Структура одинакова для всех рек: чтобы добавить реку — скопируйте
# блок "luga" и подставьте веса и границы нормализации из её PMML.

MODELS = {
    "luga": {
        "title": "Луга",
        "input_hidden_weights": np.array([
            [-1.88529711728749,  0.789588664900563],
            [ 0.696580163488472, -0.418275907658875],
            [-6.82879023527012,  2.32962161915203],
            [-2.64738467784819, -1.38527372034280],
            [-3.50564493311634,  0.941318558085521],
            [-2.51568815551344,  0.477977215460895],
            [-3.00093169653597,  2.05052585068828],
            [-1.41624689142756, -0.748463668009605],
            [-5.35045668177736,  0.103933183581216],
            [-0.338575234609482, 0.551327952448780],
            [-3.00658714432659,  2.14358834984641]
        ]),
        "hidden_bias": np.array([
            -0.126156799473621, -0.0971099332306784, -0.0131290177129621,
            -0.816117565697241,  0.791759162494855,  -1.06118309521381,
            -0.0584932048976054, -0.131628886819008,  1.41324038475371,
             0.406437847982929, -0.123737911846614
        ]),
        "hidden_output_wts": np.array([
            [0.524556095258189, 3.29400121470051, -3.71786264345922,
             -2.81427953428283, -6.98988384710971, 2.98360344445340,
             1.64788339909841, -2.97812672361198, 6.84416336975163,
             -1.83195296140828, 1.99767830404474]
        ]),
        "output_bias": np.array([-0.500796073546398]),
        "max_input": np.array([462.0, 1.9]),
        "min_input": np.array([32.0, -16.1]),
        "max_target": np.array([467.0]),
        "min_target": np.array([85.0]),
        "mean_inputs": np.array([246.78, -6.454]),
    },
    "neva": {
        "title": "Нева",
        # TODO: подставьте сюда веса модели Невы (структура та же, что у "luga").
        # Пока весов нет — раздел откроется с сообщением об ошибке расчёта.
        "input_hidden_weights": None,
        "hidden_bias": None,
        "hidden_output_wts": None,
        "output_bias": None,
        "max_input": None,
        "min_input": None,
        "max_target": None,
        "min_target": None,
        "mean_inputs": None,
    },
}


def logistic(x):
    if x > 100.0:
        return 1.0
    if x < -100.0:
        return 0.0
    return 1.0 / (1.0 + np.exp(-x))


def scale_inputs(model, input_data):
    delta = 1.0 / (model["max_input"] - model["min_input"])
    return delta * (input_data - model["min_input"])


def unscale_targets(model, output_data):
    delta = 1.0 / (model["max_target"] - model["min_target"])
    return (output_data + delta * model["min_target"]) / delta


def run_neural_net_regression(model, input_data):
    w_in = model["input_hidden_weights"]
    n_in, n_hidden = w_in.shape
    hidden = np.zeros(n_hidden)
    for j in range(n_hidden):
        z = np.sum(w_in[j, :n_in] * input_data) + model["hidden_bias"][j]
        hidden[j] = logistic(z)
    z_out = np.sum(model["hidden_output_wts"][0, :n_hidden] * hidden) \
        + model["output_bias"][0]
    return np.array([np.exp(z_out)])


def render_model_page(key):
    model = MODELS[key]
    ready = model["input_hidden_weights"] is not None
    return render_template("index.html", river=model["title"],
                           action=f"/predict/{key}", ready=ready)


@app.route("/")
def index():
    return render_model_page("luga")


@app.route("/neva")
def neva_page():
    return render_model_page("neva")


@app.route("/predict/<river>", methods=["POST"])
def predict(river):
    model = MODELS.get(river)
    if model is None:
        return jsonify({"success": False, "error": "Неизвестная река"})
    if model["input_hidden_weights"] is None:
        return jsonify({"success": False,
                        "error": "Модель для этой реки пока не подключена"})
    try:
        n = model["max_input"].size
        values = []
        for i in range(n):
            values.append(float(request.form[f"var{i + 2}"]))
        input_data = np.array(values)
        missing = input_data == -9999
        input_data[missing] = model["mean_inputs"][missing]

        scaled_input = scale_inputs(model, input_data)
        normalized_output = run_neural_net_regression(model, scaled_input)
        final_output = unscale_targets(model, normalized_output)

        return jsonify({"success": True,
                        "prediction": f"{final_output[0]:.0f}"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

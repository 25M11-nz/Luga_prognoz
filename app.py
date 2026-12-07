from flask import Flask, render_template, request, jsonify
import numpy as np
import datetime
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

MONTHS_RU = ["января", "февраля", "марта", "апреля", "мая", "июня",
             "июля", "августа", "сентября", "октября", "ноября", "декабря"]

# ================== МОДЕЛЬ ЛУГИ: уровень воды, 2 входа ==================
LUGA = {
    "title": "Луга",
    "h1": "Прогнозирование уровня воды",
    "subtitle": "Нейронная сеть для реки Луга — город Луга",
    "kind": "level",
    "fields": [
        {"name": "var2", "label": "Уровень на первый день без ледовых явлений, см", "options": None},
        {"name": "var3", "label": "Средняя температура воздуха в феврале, °C", "options": None},
    ],
    "w_in": np.array([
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
        [-3.00658714432659,  2.14358834984641],
    ]),
    "b_hid": np.array([
        -0.126156799473621, -0.0971099332306784, -0.0131290177129621,
        -0.816117565697241,  0.791759162494855,  -1.06118309521381,
        -0.0584932048976054, -0.131628886819008,  1.41324038475371,
         0.406437847982929, -0.123737911846614,
    ]),
    "w_out": np.array([[
        0.524556095258189, 3.29400121470051, -3.71786264345922,
        -2.81427953428283, -6.98988384710971, 2.98360344445340,
        1.64788339909841, -2.97812672361198, 6.84416336975163,
        -1.83195296140828, 1.99767830404474,
    ]]),
    "b_out": np.array([-0.500796073546398]),
    "in_min": np.array([32.0, -16.1]),
    "in_max": np.array([462.0, 1.9]),
    "out_min": 85.0,
    "out_max": 467.0,
    "in_mean": np.array([246.78, -6.454]),
}

# ============ МОДЕЛЬ НЕВЫ: дата ЛДСТ, 5 входов (веса из PMML) ============
CIRCULATION = [("101", "E"), ("102", "E+W"), ("103", "E+C"),
               ("104", "W"), ("105", "W+C"), ("106", "C")]

NEVA = {
    "title": "Нева",
    "h1": "Прогноз последнего дня ледостава по Новосаратовке",
    "subtitle": "Река Нева — Новосаратовка",
    "kind": "date",
    "fields": [
        {"name": "var2", "label": "Сумма холода", "options": None},
        {"name": "var3", "label": "Средняя температура воздуха в феврале, °C", "options": None},
        {"name": "var4", "label": "Снегозапас на 28 февраля, мм", "options": None},
        {"name": "var5", "label": "Тип циркуляции (ИЦ «Преоблад»)", "options": CIRCULATION},
        {"name": "var6", "label": "Средняя температура за 10 суток марта, °C", "options": None},
    ],
    "in_min": np.array([5.4, -12.0, 0.0, 101.0, -10.73]),
    "in_max": np.array([1231.5, 1.7, 155.0, 106.0, 2.65]),
    "w_in": np.array([
        [ 1.79457542052263, -0.505628840113912,  0.970461465396052,  0.0901429916731107, -1.44079666093521],
        [ 3.06028051316315, -3.22843560438634,   1.52644069617032,   0.279033836343043,  -5.77794176546309],
        [ 0.450565250786156, 1.90359445390187,  -3.15075343869501,  -0.615745629612670,  1.29049750501854],
        [-0.161749076853818, 0.865143177938446,  0.943522735014998, -0.536279175327346,  3.98067801851864],
        [-0.347804335299091, -0.0487501519702883, -0.473695067905281, 0.148720318791010,  1.44523760175283],
        [-0.642279664140361, 0.684172793540762, -1.27180197447489,  -0.662189082453142,  2.45937309285337],
        [ 3.05613208176036, -1.42045518245740,   3.20899880325838,  -0.296569635177914, -4.13651558642106],
        [ 0.151948105673683, -1.24942781738720,  0.151503040335679,  0.162998007351236, -0.407587976531703],
        [ 2.08020947043287, -2.28603298889098,   0.938980951892268,  0.0139967811993975, -2.18548108134509],
        [ 2.44966738557451, -0.143884152001145,   1.93583283836636,  -0.818167663696148, -0.315133110343089],
    ]),
    "b_hid": np.array([
        -0.216951844579911, -0.208131590264577, -2.38752327563050,
         0.0955021527745782, -1.23398223219515,  0.321966058273160,
        -0.237866261398442,  1.77346328019339,   1.40227933580463,
         1.07855429301796,
    ]),
    "w_out": np.array([[
        -1.40277388985042, 1.89781089319573, -3.00481239732373,
         5.47073137561405, -1.34499278031406, -0.686671263798346,
        -0.583275695599238, -6.40738225878833, 2.07720883450423,
        -2.61818625099427,
    ]]),
    "b_out": np.array([0.232132560801247]),
    "out_min": 46057.0,
    "out_max": 46158.0,
}

MODELS = {"luga": LUGA, "neva": NEVA}


def logistic(x):
    if x > 100.0:
        return 1.0
    if x < -100.0:
        return 0.0
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + np.exp(-z))
    ez = np.exp(z)
    return ez / (1.0 + ez)


def run_luga(x):
    """Луга: нормализация [0,1], скрытый слой — логистическая, выход — экспоненциальная."""
    x = (x - LUGA["in_min"]) / (LUGA["in_max"] - LUGA["in_min"])
    hidden = np.array([logistic(np.sum(LUGA["w_in"][j, :] * x) + LUGA["b_hid"][j])
                       for j in range(LUGA["w_in"].shape[0])])
    z = np.sum(LUGA["w_out"][0, :] * hidden) + LUGA["b_out"][0]
    out = np.exp(z)
    return out * (LUGA["out_max"] - LUGA["out_min"]) + LUGA["out_min"]


def run_neva(x):
    """Нева: нормализация [0,1], скрытый слой — tanh, выход — сигмоида (PMML SANN)."""
    x = (x - NEVA["in_min"]) / (NEVA["in_max"] - NEVA["in_min"])
    hidden = np.tanh(NEVA["w_in"].dot(x) + NEVA["b_hid"])
    z = np.sum(NEVA["w_out"][0, :] * hidden) + NEVA["b_out"][0]
    return NEVA["out_min"] + sigmoid(z) * (NEVA["out_max"] - NEVA["out_min"])


def render_model_page(key):
    m = MODELS[key]
    return render_template("index.html", river=m["title"], h1=m["h1"],
                           subtitle=m["subtitle"], kind=m["kind"],
                           action=f"/predict/{key}", fields=m["fields"],
                           ready=True)


@app.route("/")
def index():
    return render_model_page("luga")


@app.route("/neva")
def neva_page():
    return render_model_page("neva")


@app.route("/predict/<river>", methods=["POST"])
def predict(river):
    m = MODELS.get(river)
    if m is None:
        return jsonify({"success": False, "error": "Неизвестная река"})
    try:
        values = []
        for f in m["fields"]:
            raw = request.form.get(f["name"], "")
            values.append(float(raw) if raw not in ("", None) else -9999.0)
        x = np.array(values)
        missing = x == -9999
        if missing.any():
            if river == "luga":
                x[missing] = LUGA["in_mean"][missing]
            else:  # нет статистики средних — середина диапазона
                x[missing] = (m["in_min"][missing] + m["in_max"][missing]) / 2.0

        if m["kind"] == "level":
            out = run_luga(x)
            return jsonify({"success": True,
                            "prediction": f"{out:.0f}", "unit": "см"})

        serial = run_neva(x)
        # Серийный номер привязан к 2026 году (рамка обучающей выборки).
        # День и месяц берём из этой рамки, год подставляем по текущему сезону:
        # прогноз, сделанный с сентября по декабрь, относится к весне следующего года.
        base = datetime.date(1899, 12, 30) + datetime.timedelta(days=int(serial))
        today = datetime.date.today()
        season_year = today.year + 1 if today.month >= 9 else today.year
        try:
            d = base.replace(year=season_year)
        except ValueError:  # 29 февраля в невисокосный сезонный год
            d = datetime.date(season_year, 2, 28)
        text = f"{d.day} {MONTHS_RU[d.month - 1]} {season_year} г."
        return jsonify({"success": True, "prediction": text, "unit": ""})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

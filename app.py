# app_model_columns_grouped_styled_fixed.py
import os, joblib, pickle, re
import pandas as pd
from dash import Dash, dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

# Helpers
def safe_id(x: str) -> str:
    s = x.replace('.', '_DOT_')
    s = re.sub(r'[^0-9A-Za-z_\-]', '_', s)
    return s

def safe_load(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)

# Load model + model_columns
model = safe_load("rf_model.pkl")         # your trained model file
model_columns = safe_load("model_columns.pkl")
if isinstance(model_columns, pd.Series):
    model_columns = model_columns.tolist()

# Categorical groups
categorical_values_map = {
    "job": ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired', 'self-employed', 'services',
            'student', 'technician', 'unemployed', 'unknown'],
    "marital": ['divorced', 'married', 'single', 'unknown'],
    "education": ["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
                  "professional.course", "university.degree", "unknown"],
    "default": ["no", "unknown", "yes"],
    "housing": ["no", "unknown", "yes"],
    "loan": ["no", "unknown", "yes"],
    "contact": ["cellular", "telephone"],
    "month": ['apr', 'aug', 'dec', 'jul', 'jun', 'mar', 'may', 'nov', 'oct', 'sep'],
    "day_of_week": ['fri', 'mon', 'thu', 'tue', 'wed'],
    "poutcome": ["failure","nonexistent","success"]
}

# feature descriptions
feature_descriptions = {
    # categorical groups
    "job": ("Client occupation. Different jobs often correlate with financial stability and "
            "likelihood to subscribe to financial products."),
    "marital": ("Client marital status (single / married / divorced). Useful to profile household "
                "dynamics and financial responsibility."),
    "education": ("Highest educational attainment. Education level may influence product uptake."),
    "default": ("Indicates if the client currently has any credit in default — a signal of credit risk."),
    "housing": ("Whether the client has an active housing loan or mortgage."),
    "loan": ("Whether the client has a personal loan. Impacts disposable income."),
    "contact": ("Type of contact used (cellular or telephone). Some channels reach clients more effectively."),
    "month": ("Month of the last contact within the campaign — seasonal effects often matter."),
    "day_of_week": ("Day of week of the last contact — some days may yield better responses."),
    "poutcome": ("Outcome of the previous marketing campaign (e.g. success/failure/nonexistent)."),
    # numeric
    "duration": ("Duration of the last contact in seconds. This feature strongly affects the outcome "
                 "(e.g., duration=0 is highly predictive of 'no')."),
    "campaign": ("Number of contacts performed during this campaign for this client."),
    "pdays": ("Days since the client was last contacted from a previous campaign (-1 means never contacted)."),
    "previous": ("Number of contacts performed before this campaign for the same client."),
    "emp.var.rate": ("Quarterly employment variation rate — reflects labor market dynamics."),
    "cons.price.idx": ("Monthly consumer price index — a measure of inflation/price levels."),
    "cons.conf.idx": ("Monthly consumer confidence index — reflects consumers' confidence in the economy."),
    "euribor3m": ("Daily 3-month Euribor rate — a short-term market interest rate."),
    "nr.employed": ("Quarterly number of employees — indicates employment levels in the economy."),
    "age": ("Client age in years."),
    # fallback description for any remaining dummies
    "default_desc": ("Binary indicator: set to 1 if the specific condition is true for the client; "
                     "otherwise 0.")
}

# Detect groups present in model_columns
group_to_modelcols = {}
for group, cats in categorical_values_map.items():
    found = {}
    for cat in cats:
        candidate = f"{group}_{cat}"
        if candidate in model_columns:
            found[cat] = candidate
        elif cat in model_columns:
            found[cat] = cat
    if found:
        group_to_modelcols[group] = found

# Numeric columns (keep mapping for description display)
numeric_feature_descriptions = {
    "age":"Age (years)",
    "duration":"Last contact duration (sec)",
    "campaign":"Contacts in this campaign",
    "pdays":"Days since last contact (-1 = never)",
    "previous":"Previous contacts",
    "emp.var.rate":"Employment variation rate",
    "cons.price.idx":"Consumer price index",
    "cons.conf.idx":"Consumer confidence index",
    "euribor3m":"3-month Euribor",
    "nr.employed":"Number of employees"
}
numeric_cols = [c for c in model_columns if c in numeric_feature_descriptions]

# Remaining columns (standalone dummies not in groups and not numeric)
covered = set()
for mapping in group_to_modelcols.values():
    covered.update(mapping.values())
covered.update(numeric_cols)
remaining_cols = [c for c in model_columns if c not in covered]

# Prepare safe id maps (original -> safe)
orig_to_safe = {col: safe_id(col) for col in model_columns}
safe_to_orig = {v: k for k, v in orig_to_safe.items()}

# Build Dash app
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Bank Marketing"

# Build controls with descriptions beneath each control
controls = []
for group, mapping in group_to_modelcols.items():
    # options: include a Reference option for drop_first case
    options = [{"label":"Reference (implicit)", "value":"_REF_"}]
    for cat, model_col in mapping.items():
        label = str(cat)
        options.append({"label": label, "value": model_col})

    # main control row
    controls.append(
        dbc.Row([
            dbc.Col(html.Label(group.replace('_',' ').title(), className="form-label fw-bold"), width=3),
            dbc.Col(
                dcc.Dropdown(
                    id=f"group-{group}",
                    options=options,
                    value=options[0]["value"],
                    clearable=False,
                    placeholder=f"Select {group}",
                    style={"width":"100%"}
                ),
                width=6
            ),
            dbc.Col(html.Small("Choose one option. Reference = implicit all zeros.", className="text-muted"), width=3)
        ], className="mb-1")
    )
    # description row (full width under control)
    desc_text = feature_descriptions.get(group, feature_descriptions.get("default_desc"))
    controls.append(
        dbc.Row([
            dbc.Col(html.Small(desc_text, className="text-muted fst-italic"), width=12)
        ], className="mb-3")
    )

# Numeric inputs with description
for n in numeric_cols:
    pretty = numeric_feature_descriptions.get(n, n)
    desc_text = feature_descriptions.get(n, feature_descriptions.get("default_desc"))
    controls.append(
        dbc.Row([
            dbc.Col(html.Label(pretty, className="form-label fw-bold"), width=3),
            dbc.Col(dbc.Input(id=f"num-{safe_id(n)}", type="number", value=0, size="sm"), width=5),
            dbc.Col(html.Small(desc_text, className="text-muted"), width=4)
        ], className="mb-1")
    )
    controls.append(
        dbc.Row([dbc.Col(html.Small(" ", className="text-muted"), width=12)], className="mb-2")
    )

# Remaining dummy columns (0/1) with a small description
for c in remaining_cols:
    desc_text = feature_descriptions.get(c, feature_descriptions.get("default_desc"))
    controls.append(
        dbc.Row([
            dbc.Col(html.Label(c, className="form-label fw-bold"), width=3),
            dbc.Col(
                dcc.Dropdown(
                    id=f"input-{safe_id(c)}",
                    options=[{"label":"0 (No)","value":0},{"label":"1 (Yes)","value":1}],
                    value=0,
                    clearable=False,
                    style={"width":"100%"}
                ), width=5),
            dbc.Col(html.Small(desc_text, className="text-muted"), width=4)
        ], className="mb-3")
    )

# Card
form_card = dbc.Card(
    dbc.CardBody([
        html.H4("Input features", className="card-title"),
        html.P("Provide values for features below. Each description explains why the feature matters.", className="text-muted"),
        html.Hr(),
        dbc.Form(controls)
    ]),
    className="shadow-sm", style={"borderRadius":"10px", "padding":"10px"}
)

# Page layout
app.layout = html.Div(
    style={
        "backgroundColor": "#f5f8fb",
        "minHeight": "100vh",
        "padding": "30px"
    },
    children=[
        dbc.Container([
            html.Div([
                html.H1("Bank Deposit Prediction", style={"textAlign":"center", "marginBottom":"6px", "color":"#083d77", "fontWeight":"700"}),
                html.P("choose values and see model probability. Each field includes a concise explanation.", style={"textAlign":"center", "color":"#2b4f6f"}),
            ], style={"paddingTop":"6px", "paddingBottom":"12px"}),
            dbc.Row([
                dbc.Col(form_card, width=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H5("Run prediction", className="card-title"),
                            html.P("Click Predict to compute the predicted probability for subscription."),
                            dbc.Button("Predict", id="btn-predict", color="primary", className="me-2"),
                            html.Div(id="prediction-output", style={"marginTop":"12px"})
                        ])
                    ], className="shadow-sm", style={"borderRadius":"10px", "padding":"10px"})
                ], width=4)
            ], className="g-4")
        ], fluid=False)
    ]
)

# Callback
group_state_ids = [f"group-{g}" for g in group_to_modelcols.keys()]
num_state_ids = [f"num-{safe_id(n)}" for n in numeric_cols]
rem_state_ids = [f"input-{safe_id(c)}" for c in remaining_cols]
all_state_ids = group_state_ids + num_state_ids + rem_state_ids

@app.callback(
    Output("prediction-output", "children"),
    Input("btn-predict", "n_clicks"),
    [State(sid, "value") for sid in all_state_ids]
)
def predict_clicked(n_clicks, *vals):
    if not n_clicks:
        return ""
    inputs = dict(zip(all_state_ids, vals))

    # start feature vector with zeros
    data = {col: 0.0 for col in model_columns}

    # groups: set chosen model_col = 1 if not reference
    for g in group_to_modelcols.keys():
        sel = inputs.get(f"group-{g}")
        if sel and sel != "_REF_":
            data[sel] = 1.0

    # numeric
    for n in numeric_cols:
        v = inputs.get(f"num-{safe_id(n)}")
        try:
            data[n] = float(v)
        except Exception:
            data[n] = 0.0

    # remaining dummies
    for c in remaining_cols:
        v = inputs.get(f"input-{safe_id(c)}")
        try:
            data[c] = float(v)
        except Exception:
            data[c] = 0.0

    # build DataFrame in same order as model_columns
    df_row = pd.DataFrame([data], columns=model_columns)

    # predict
    try:
        proba = model.predict_proba(df_row)[0]
        prob_yes = float(proba[1])
        label = "✅ YES" if prob_yes >= 0.5 else "❌ NO"
        rows = [html.Tr([html.Td(c), html.Td(df_row.iloc[0][c])]) for c in model_columns[:12]]
        return dbc.Card(dbc.CardBody([
            html.H5(f"{label}", style={"color":"#0b6fb5"}),
            html.P(f"Predicted probability of YES: {prob_yes:.3f}"),
            html.Hr(),
            html.P("Sample of input vector:"),
            dbc.Table([html.Thead(html.Tr([html.Th("feature"), html.Th("value")])),
                       html.Tbody(rows)], bordered=True, size="sm")
        ]), color="light")
    except Exception as e:
        return dbc.Alert(f"Prediction error: {e}", color="danger")

# Run
if __name__ == "__main__":
    app.run(debug=True)
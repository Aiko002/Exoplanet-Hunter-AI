from flask import Flask, request, jsonify
from flask_cors import CORS
from predictor import load_model_once, predict_from_csv_fileobj

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": ["http://localhost:3000", "http://localhost:5173"]}})

# Load model at startup (Flask 3 no longer has before_first_request)
model = load_model_once()

@app.get("/api/health")
def health():
    return jsonify({"status": "ok"}), 200

@app.post("/api/predict-csv")
def predict_csv():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded under field 'file'"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        results = predict_from_csv_fileobj(file, model=model, max_rows=50000)
        top = results["rows"][:50]
        return jsonify({
            "summary": results["summary"],
            "columns": results["columns"],
            "rows": top,
            "truncated": len(results["rows"]) > len(top)
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)



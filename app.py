import os
import json
from flask import Flask, render_template, redirect, url_for, flash, send_from_directory, abort
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from flask_wtf import FlaskForm
from flask_wtf.csrf import CSRFProtect
from werkzeug.security import generate_password_hash, check_password_hash

from models import db, User
from forms import RegisterForm, LoginForm
from analysis.pipeline import ToolWearPipeline

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "change-this-secret-key-before-deploy")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///site.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)
csrf = CSRFProtect(app)
login_manager = LoginManager(app)
login_manager.login_view = "signin"
login_manager.login_message = "Please sign in to access the protected AIM-01 research dashboard."

class ActionForm(FlaskForm):
    pass

with app.app_context():
    db.create_all()

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

def get_analysis_data():
    summary_path = os.path.join(app.root_path, "outputs", "tables", "summary_stats.json")
    if not os.path.exists(summary_path):
        pipeline = ToolWearPipeline(base_dir=app.root_path)
        return pipeline.run()
    with open(summary_path, "r", encoding="utf-8") as f:
        return json.load(f)

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    form = RegisterForm()
    if form.validate_on_submit():
        existing = User.query.filter_by(email=form.email.data.lower().strip()).first()
        if existing:
            flash("An account with that email already exists. Please sign in.", "danger")
            return render_template("signup.html", form=form)
        user = User(
            email=form.email.data.lower().strip(),
            password_hash=generate_password_hash(form.password.data),
        )
        db.session.add(user)
        db.session.commit()
        flash("Account created successfully! Please sign in to access the dashboard.", "success")
        return redirect(url_for("signin"))
    return render_template("signup.html", form=form)

@app.route("/signin", methods=["GET", "POST"])
def signin():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data.lower().strip()).first()
        if user and check_password_hash(user.password_hash, form.password.data):
            login_user(user)
            flash("Welcome to the AIM-01 Tool Wear Degradation Dashboard.", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid email or password. Please try again.", "danger")
    return render_template("signin.html", form=form)

@app.route("/dashboard")
@login_required
def dashboard():
    action_form = ActionForm()
    try:
        results = get_analysis_data()
    except Exception as e:
        flash(f"Data processing error: {str(e)}", "danger")
        results = None
    return render_template("dashboard.html", results=results, action_form=action_form)

@app.route("/run-analysis", methods=["POST"])
@login_required
def run_pipeline_route():
    try:
        pipeline = ToolWearPipeline(base_dir=app.root_path)
        res = pipeline.run()
        flash(f"AIM-01 pipeline refreshed successfully in {res['processing_time_ms']} ms (n = {res['cleaning_summary']['final_clean_rows']}).", "success")
    except Exception as e:
        flash(f"Pipeline execution error: {str(e)}", "danger")
    return redirect(url_for("dashboard"))

@app.route("/simulate-error", methods=["POST"])
@login_required
def simulate_error():
    try:
        broken_pipeline = ToolWearPipeline(base_dir=app.root_path)
        broken_pipeline.raw_path = os.path.join(app.root_path, "data", "missing_benchmark_file.csv")
        broken_pipeline.load_data()
    except FileNotFoundError as e:
        flash(f"Handled Expected Error Gracefully: {str(e)}", "danger")
    return redirect(url_for("dashboard"))

@app.route("/download/<file_type>")
@login_required
def download_output(file_type):
    if file_type == "csv":
        return send_from_directory(os.path.join(app.root_path, "data"), "cleaned_aim01_type_m.csv", as_attachment=True)
    elif file_type == "json":
        return send_from_directory(os.path.join(app.root_path, "outputs", "tables"), "summary_stats.json", as_attachment=True)
    abort(404)

@app.route("/outputs/<subdir>/<path:filename>")
@login_required
def protected_outputs(subdir, filename):
    if subdir not in {"static", "animations", "tables"}:
        abort(404)
    return send_from_directory(os.path.join(app.root_path, "outputs", subdir), filename)

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/signout", methods=["POST"])
@login_required
def signout():
    logout_user()
    return render_template("signout.html")

if __name__ == "__main__":
    app.run(debug=True)
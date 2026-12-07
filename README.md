# AIM-01: Tool Wear Degradation Analytics Web Application

- **Student:** Zhyruz Ydlazir D. Acosta
- **Student Number:** TUPM-26-1826
- **Email:** zhyruzydlazir.acosta@tup.edu.ph
- **Course:** Computer Programming 1 (AY 2026–2027), TUP Manila
- **Assigned Topic ID:** `AIM-01` (Pillar 6: AI and Predictive Maintenance — Tool Wear Degradation)

## Dataset & Unique Filter
- **Source:** AI4I 2020 Predictive Maintenance Dataset (`ai4i2020.csv`), UCI Machine Learning Repository (ID 601), CC BY 4.0 License.
- **Synthetic Data Disclosure:** Publicly documented synthetic benchmark simulating CNC milling operations (10,000 rows).
- **Unique Filter:** `Type == 'M'` (Medium-quality product variant, retaining **2,997** valid observations).
- **Variables:** `Tool wear [min]`, `Torque [Nm]`, `Rotational speed [rpm]`, `Machine failure` (`0` = Nominal, `1` = Failure).

## Setup & Execution
1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Configure environment secret key (optional; defaults to local fallback):
   ```powershell
   \$env:SECRET_KEY="replace-with-random-secret-key"
   ```
4. Run the standalone pipeline (optional; also triggered via Dashboard):
   ```powershell
   python analysis\pipeline.py
   ```
5. Launch the Flask application:
   ```powershell
   python app.py
   ```
6. Open `http://127.0.0.1:5000`, register a `@tup.edu.ph` account on **Sign Up**, sign in, and explore the protected **Dashboard**.
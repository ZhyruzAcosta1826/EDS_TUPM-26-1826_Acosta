from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import DataRequired, Email, EqualTo, Length, ValidationError

class RegisterForm(FlaskForm):
    email = StringField(
        "TUP Email Address",
        validators=[DataRequired(), Email(), Length(max=120)],
    )
    password = PasswordField(
        "Password",
        validators=[
            DataRequired(),
            Length(min=6, max=64, message="Password must be at least 6 characters long."),
        ],
    )
    confirm_password = PasswordField(
        "Confirm Password",
        validators=[
            DataRequired(),
            EqualTo("password", message="Passwords must match."),
        ],
    )
    submit = SubmitField("Create Account")

    def validate_email(self, field):
        if not field.data.lower().strip().endswith("@tup.edu.ph"):
            raise ValidationError("Registration requires an official @tup.edu.ph email address.")

class LoginForm(FlaskForm):
    email = StringField(
        "TUP Email Address",
        validators=[DataRequired(), Email()],
    )
    password = PasswordField(
        "Password",
        validators=[
            DataRequired(),
            Length(min=6, max=64, message="Password must be at least 6 characters long."),
        ],
    )
    submit = SubmitField("Sign In")

    def validate_email(self, field):
        if not field.data.lower().strip().endswith("@tup.edu.ph"):
            raise ValidationError("Please sign in using your @tup.edu.ph email address.")
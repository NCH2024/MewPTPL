import flet as ft

BLUE = "#3972F6"
RED = "#DB4357"


def label(text):
    return ft.Text(text, size=16, weight=ft.FontWeight.W_600)


def note(text=""):
    return ft.Text(text, size=13, color=ft.Colors.ON_SURFACE_VARIANT)


def card(*children):
    return ft.Container(
        ft.Column(
            list(children),
            spacing=11,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
        padding=18,
        bgcolor=ft.Colors.SURFACE,
        border_radius=26,
    )


def button(text, handler, icon=None, primary=True):
    cls = ft.FilledButton if primary else ft.OutlinedButton
    return cls(text, on_click=handler, icon=icon, height=50)


def choice(title, options, value=None):
    return ft.Dropdown(
        label=title,
        value=value,
        options=[ft.dropdown.Option(k, v) for k, v in options],
        border_radius=16,
        text_size=14,
        border_color=ft.Colors.OUTLINE_VARIANT,
    )


def section(title, icon, accent):
    return ft.Row(
        [ft.Icon(icon, size=20, color=accent), ft.Container(label(title), expand=True)],
        spacing=9,
    )


def header(title, subtitle):
    return ft.Container(
        ft.Column(
            [
                ft.Text(
                    "M E W P T P L", size=11, weight="bold", color=ft.Colors.PRIMARY
                ),
                ft.Text(title, size=32, weight="bold"),
                note(subtitle),
            ],
            spacing=3,
        ),
        padding=ft.padding.only(top=18, bottom=10),
    )

"""Tkinter configuration interface and Pygame entry point for ParticleSim."""

import re
import numpy as np
import pygame
import tkinter as tk
from tkinter import ttk
from decimal import Decimal, InvalidOperation
from particlesim.simulation import Particle, ParticleSim, isnumeric, _valid_3d_vector

_NUMERIC_INTEGER_INPUT_PATTERN = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+]?\d*)?"
)

_NUMERIC_POSITIVE_INTEGER_INPUT_PATTERN = re.compile(
    r"[+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+]?\d*)?"
)

_NUMERIC_FLOAT_INPUT_PATTERN = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d*)?"
)

_NUMERIC_POSITIVE_FLOAT_INPUT_PATTERN = re.compile(
    r"[+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d*)?"
)


def main():
    """Display the simulation settings window and start the simulation."""
    datacontroller = DataController()

    prompt = SimulationPrompt(datacontroller)
    prompt.mainloop()
    if not prompt.confirmed:
        return

    simulation = Simulation(datacontroller)

    pygame.init()

    simdisplay = SimulationDisplay(simulation)
    simdisplay.run()

    pygame.quit()


def rand_arange(min: float, max: float):
    """Draw a floating-point value uniformly from an inclusive range.

    Parameters:
        min (float): Lower bound of the range.
        max (float): Upper bound of the range.

    Returns:
        float: Random value greater than or equal to min and less than max.
    """
    assert isnumeric(min), f"Expected numerical minimum, got {type(min)}"
    assert isnumeric(max), f"Expected numerical maximum, got {type(max)}"
    assert min <= max, f"Invalid range: start {min} must be <= end {max}."

    rand = np.random.rand()
    return (max - min) * rand + min


def rand_unit_vector():
    """Generate a random unit vector in three dimensions.

    Returns:
        np.ndarray: A normally distributed 3D vector normalized to length one.
    """
    vector = np.random.normal(size=3)
    length = np.linalg.norm(vector)
    return vector / length


class IntEntry(ttk.Entry):
    """Tkinter entry widget that accepts only valid integer input. Optionally also constrains for positive integers."""

    def __init__(self, parent, is_positive: bool = False, **kwargs):
        """Attach (positive) integer-validation logic to the entry widget."""
        super().__init__(parent, **kwargs)
        self.last_int = None

        self.set_strictly_positive(is_positive)

        self._reg_command = self.register(self._is_valid_int_keystroke)

        self.configure(validate="key", validatecommand=(self._reg_command, "%P"))

    def set_strictly_positive(self, val: bool):
        """Configure whether only positive integer values are accepted.

        Parameters:
            val (bool): True to require positive values; otherwise False.
        """
        if not isinstance(val, bool):
            raise TypeError(f"Expected bool, got {type(val)}")

        self.is_positive = val

    def _is_valid_int_keystroke(self, val: str) -> bool:
        """Allow partial decimal and scientific-notation values while typing."""
        if self.is_positive:
            return (
                val in ("", "+")
                or _NUMERIC_POSITIVE_INTEGER_INPUT_PATTERN.fullmatch(val) is not None
            )
        return (
            val in ("", "-", "+")
            or _NUMERIC_INTEGER_INPUT_PATTERN.fullmatch(val) is not None
        )

    def get_int(self, default=None):
        """Return the current value as an integer, or the fallback when invalid.

        Args:
            default: Value to return when the widget is empty or contains a
                malformed number.

        Returns:
            An integer or the provided fallback.
        """
        raw = self.get().strip()
        try:
            if raw == "":
                return None

            value = Decimal(raw)
            if not value.is_finite() or value != value.to_integral_value():
                raise InvalidOperation
            return int(value)
        except (InvalidOperation, ValueError):
            self.flash_invalid()
            return default

    def set_value(self, val: int | None):
        """Programmatically set the widget text using a compact numeric format."""
        if val is None:
            self.delete(0, "end")
            return
        self.last_int = val
        self.configure(validate="none")
        self.delete(0, "end")
        formatted = f"{val:n}"
        self.insert(0, formatted)
        self.configure(validate="key", validatecommand=(self._reg_command, "%P"))

    def flash_invalid(self):
        """Brief visual cue when an incomplete string is submitted."""
        # Simple bell / alert
        self.bell()

    def unfocus(self):
        """Return keyboard focus to the parent container without losing state."""
        # Passes keyboard focus up to the parent frame/window
        self.master.focus_set()

    def undo_last_change(self):
        """Restore the integer value last stored programmatically."""
        if self.last_int is None:
            raise ValueError("IntEntry: No value to undo to")
        self.set_value(self.last_int)


class FloatEntry(ttk.Entry):
    """Tkinter entry widget that accepts only valid floating-point input. Optionally also constrains for positive integers."""

    def __init__(self, parent, is_positive=False, **kwargs):
        """Attach (positive) float-validation logic to the entry widget."""
        super().__init__(parent, **kwargs)
        self.last_float = None

        self.set_strictly_positive(is_positive)

        self._reg_command = self.register(self._is_valid_float_keystroke)

        self.configure(validate="key", validatecommand=(self._reg_command, "%P"))

    def set_strictly_positive(self, val: bool):
        """Configure whether only positive floating-point values are accepted.

        Parameters:
            val (bool): True to require positive values; otherwise False.
        """
        if not isinstance(val, bool):
            raise TypeError(f"Expected bool, got {type(val)}")

        self.is_positive = val

    def _is_valid_float_keystroke(self, val: str) -> bool:
        """Allow partial decimal and scientific-notation values while typing."""
        if self.is_positive:
            return (
                val in ("", "+", ".", "+.")
                or _NUMERIC_POSITIVE_FLOAT_INPUT_PATTERN.fullmatch(val) is not None
            )
        return (
            val in ("", "-", "+", ".", "-.", "+.")
            or _NUMERIC_FLOAT_INPUT_PATTERN.fullmatch(val) is not None
        )

    def get_float(self, default=None):
        """Return the current value as a float, or the fallback when invalid.

        Args:
            default: Value to return when the widget is empty or contains a
                malformed number.

        Returns:
            A float or the provided fallback.
        """
        raw = self.get().strip()
        try:
            if raw == "":
                return None

            return float(raw)
        except ValueError:
            self.flash_invalid()
            return default

    def set_value(self, val: float | None):
        """Programmatically set the widget text using a compact numeric format."""
        if val is None:
            self.delete(0, "end")
            return
        self.last_float = val
        self.configure(validate="none")
        self.delete(0, "end")
        # Format cleanly: strip redundant trailing zeros while handling scientific/regular floats
        formatted = f"{val:g}"
        self.insert(0, formatted)
        self.configure(validate="key", validatecommand=(self._reg_command, "%P"))

    def flash_invalid(self):
        """Brief visual cue when an incomplete string is submitted."""
        # Simple bell / alert
        self.bell()

    def unfocus(self):
        """Return keyboard focus to the parent container without losing state."""
        # Passes keyboard focus up to the parent frame/window
        self.master.focus_set()

    def undo_last_change(self):
        """Restore the floating-point value last stored programmatically."""
        if self.last_float is None:
            raise ValueError("FloatEntry: No value to undo to")
        self.set_value(self.last_float)


class DataController:
    """Store and validate settings used to construct a particle simulation.

    Attributes:
        n_particles (int): Number of particles to generate.
        cor (float): Coefficient of restitution.
        mass_range (tuple): Inclusive random-mass range.
        radius_range (tuple): Inclusive random-radius range.
        speed_range (tuple): Inclusive random-speed range.
        gravity (np.ndarray): Gravity vector with shape (3,).
        bbox_dims (np.ndarray): Bounding-box dimensions with shape (3,).
    """

    def __init__(
        self,
        n_particles=20,
        cor=1,
        mass_range=(1, 1),
        radius_range=(1, 1),
        speed_range=(0, 0),
        gravity=None,
        bbox_dims=None,
    ):
        """Initialize simulation settings with defaults or provided values.

        Parameters:
            n_particles (int): Number of particles to generate.
            cor (numeric): Coefficient of restitution in the range [0, 1].
            mass_range (tuple): Two-element random-mass range.
            radius_range (tuple): Two-element random-radius range.
            speed_range (tuple): Two-element random-speed range.
            gravity (array-like or None): Gravity vector with shape (3,).
            bbox_dims (array-like or None): Bounding-box dimensions with shape (3,).
        """

        self.set_n_particles(n_particles)
        self.set_cor(cor)
        self.set_mass_range(mass_range)
        self.set_radius_range(radius_range)
        self.set_speed_range(speed_range)

        if gravity is None:
            gravity = np.array([0.0, -10.0, 0.0])
        self.set_gravity(gravity)

        if bbox_dims is None:
            bbox_dims = np.array([50.0, 50.0, 1.0])
        self.set_bbox_dims(bbox_dims)

    def set_n_particles(self, n_particles):
        """Set the number of particles.

        Parameters:
            n_particles (int): Positive number of particles.
        """
        if not isinstance(n_particles, (int, np.integer)):
            raise TypeError(f"Expected integer, got {type(n_particles)}.")

        if n_particles < 1:
            raise ValueError("Expected value greater than 0.")

        self.n_particles = int(n_particles)

    def get_n_particles(self):
        """Return the number of particles.

        Returns:
            int: Configured particle count.
        """
        return self.n_particles

    def set_cor(self, cor):
        """Set the coefficient of restitution.

        Parameters:
            cor (numeric): Coefficient in the range [0, 1].
        """
        if not isnumeric(cor):
            raise TypeError(f"Expected number, got {type(cor)}.")

        if (cor < 0) or (cor > 1):
            raise ValueError(
                "Unphysical coefficient of restitution: out of [0, 1] range."
            )

        self.cor = float(cor)

    def get_cor(self):
        """Return the coefficient of restitution.

        Returns:
            float: Configured coefficient of restitution.
        """
        return self.cor

    def set_mass_range(self, mass_range):
        """Set the inclusive random-mass range.

        Parameters:
            mass_range (tuple): Positive lower and upper mass bounds.
        """
        if not isinstance(mass_range, tuple):
            raise TypeError(f"Expected tuple, got {type(mass_range)}.")

        if len(mass_range) != 2:
            raise ValueError(
                f"Expected tuple of length 2, got tuple of length {len(mass_range)}."
            )

        if not all([isnumeric(x) for x in mass_range]):
            bad_types = sorted(
                {type(x).__name__ for x in mass_range if not isnumeric(x)}
            )
            raise TypeError(f"Expected tuple of numbers, got types {bad_types}")

        if any([x <= 0 for x in mass_range]):
            raise ValueError("Unphysical negative or zero mass.")

        if mass_range[0] > mass_range[1]:
            raise ValueError(
                f"Invalid range {mass_range}: start {mass_range[0]} must be <= end {mass_range[1]}."
            )

        self.mass_range = mass_range

    def get_mass_range(self):
        """Return the random-mass range.

        Returns:
            tuple: Configured lower and upper mass bounds.
        """
        return self.mass_range

    def set_radius_range(self, radius_range):
        """Set the inclusive random-radius range.

        Parameters:
            radius_range (tuple): Positive lower and upper radius bounds.
        """
        if not isinstance(radius_range, tuple):
            raise TypeError(f"Expected tuple, got {type(radius_range)}.")

        if len(radius_range) != 2:
            raise ValueError(
                f"Expected tuple of length 2, got tuple of length {len(radius_range)}."
            )

        if not all([isnumeric(x) for x in radius_range]):
            bad_types = sorted(
                {type(x).__name__ for x in radius_range if not isnumeric(x)}
            )
            raise TypeError(f"Expected tuple of numbers, got types {bad_types}")

        if any([x <= 0 for x in radius_range]):
            raise ValueError("Unphysical negative or zero radius.")

        if radius_range[0] > radius_range[1]:
            raise ValueError(
                f"Invalid range {radius_range}: start {radius_range[0]} must be <= end {radius_range[1]}."
            )

        self.radius_range = radius_range

    def get_radius_range(self):
        """Return the random-radius range.

        Returns:
            tuple: Configured lower and upper radius bounds.
        """
        return self.radius_range

    def set_speed_range(self, speed_range):
        """Set the inclusive random-speed range.

        Parameters:
            speed_range (tuple): Non-negative lower and upper speed bounds.
        """
        if not isinstance(speed_range, tuple):
            raise TypeError(f"Expected tuple, got {type(speed_range)}.")

        if len(speed_range) != 2:
            raise ValueError(
                f"Expected tuple of length 2, got tuple of length {len(speed_range)}."
            )

        if not all([isnumeric(x) for x in speed_range]):
            bad_types = sorted(
                {type(x).__name__ for x in speed_range if not isnumeric(x)}
            )
            raise TypeError(f"Expected tuple of numbers, got types {bad_types}")

        if any([x < 0 for x in speed_range]):
            raise ValueError("Unphysical negative speed.")

        if speed_range[0] > speed_range[1]:
            raise ValueError(
                f"Invalid range {speed_range}: start {speed_range[0]} must be <= end {speed_range[1]}."
            )

        self.speed_range = speed_range

    def get_speed_range(self):
        """Return the random-speed range.

        Returns:
            tuple: Configured lower and upper speed bounds.
        """
        return self.speed_range

    def set_gravity(self, gravity):
        """Set the gravity vector.

        Parameters:
            gravity (array-like): Numeric vector with shape (3,).
        """
        self.gravity = _valid_3d_vector(gravity)

    def get_gravity(self):
        """Return the gravity vector.

        Returns:
            np.ndarray: Gravity vector with shape (3,).
        """
        return self.gravity

    def set_bbox_dims(self, bbox_dims):
        """Set the non-negative bounding-box dimensions.

        Parameters:
            bbox_dims (array-like): Width, height, and depth with shape (3,).
        """
        bbox_dims = _valid_3d_vector(bbox_dims)

        if any([x < 0 for x in bbox_dims]):
            raise ValueError("Unphysical negative bounding box dimension(s).")

        self.bbox_dims = bbox_dims

    def get_bbox_dims(self):
        """Return the bounding-box dimensions.

        Returns:
            np.ndarray: Width, height, and depth with shape (3,).
        """
        return self.bbox_dims


class SimulationPrompt(tk.Tk):
    """Tkinter window that collects and validates particle simulation settings."""

    def __init__(self, datacontroller: DataController):
        """Initialize the settings window.

        Parameters:
            datacontroller (DataController): Shared simulation configuration.
        """
        super().__init__()

        self.datacontroller = datacontroller

        self.title("Simulation settings")
        self.geometry("500x300")
        self.confirmed = False

        self.construct_header()

        col_0_width = 150

        particlecontrols = ParticleControls(self, datacontroller)
        particlecontrols.grid(column=0, row=1, sticky="ew", padx=4)
        particlecontrols.columnconfigure(0, minsize=col_0_width)

        stagecontrols = StageControls(self, datacontroller)
        stagecontrols.grid(column=0, row=2, sticky="ew", padx=4)
        stagecontrols.columnconfigure(0, minsize=col_0_width)

        self.construct_confirm_button()

        self.columnconfigure(0, weight=1)

    def construct_header(self):
        """Create the settings-window title label."""
        header = ttk.Label(
            self,
            text="Simulation Settings",
            font=("TkDefaultFont", 15, "bold"),
            anchor="center",
        )
        header.grid(column=0, row=0, sticky="ew")

    def construct_confirm_button(self):
        """Create the button that confirms the displayed settings."""
        confirm_button = ttk.Button(self, text="Confirm", command=self.confirm)
        confirm_button.grid(column=0, row=3, pady=(16, 8))

    def confirm(self):
        """Record confirmation and close the settings window."""
        self.confirmed = True
        self.destroy()


class ParticleControls(ttk.Frame):
    """Controls for particle properties of the simulation."""

    def __init__(self, parent, datacontroller: DataController):
        """Initialize particle configuration controls.

        Parameters:
            parent (tk.Widget): Parent Tkinter container.
            datacontroller (DataController): Shared simulation configuration.
        """
        super().__init__(parent)

        self.datacontroller = datacontroller

        header = ttk.Label(
            self,
            text="Particle Settings",
            font=("TkDefaultFont", 12),
            anchor="center",
        )
        header.grid(column=0, row=0, pady=(8, 2), sticky="ew", columnspan=4)

        self.construct_n_particles_setting(row=1)
        self.construct_cor_settings(row=2)
        self.construct_mass_range_setting(row=3)
        self.construct_radius_range_setting(row=4)
        self.construct_speed_range_setting(row=5)

        self.columnconfigure(1, weight=1)
        self.columnconfigure(3, weight=1)

    def construct_n_particles_setting(self, row):
        """Create the number-of-particles entry control.

        Parameters:
            row (int): Grid row in the parent frame.
        """
        # Set label
        label = ttk.Label(
            self,
            text="Number of particles:",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        label.grid(column=0, row=row, sticky="ew", padx=(0, 2))

        # Make entry
        entry_n_particles = IntEntry(self, is_positive=True)
        entry_n_particles.set_value(self.datacontroller.get_n_particles())
        entry_n_particles.grid(column=1, row=row, sticky="ew", columnspan=3)

        # Define enter and losefocus functionality
        def set_n_particles():
            """Validate and apply the particle-count entry."""
            val = entry_n_particles.get_int()
            if val is None:
                entry_n_particles.undo_last_change()
                entry_n_particles.unfocus()
                return

            entry_n_particles.set_value(val)
            entry_n_particles.unfocus()
            self.datacontroller.set_n_particles(val)

        entry_n_particles.bind("<Return>", lambda event: set_n_particles())
        entry_n_particles.bind(
            "<FocusOut>", lambda event: entry_n_particles.undo_last_change()
        )

    def construct_cor_settings(self, row):
        """Create the coefficient-of-restitution entry control.

        Parameters:
            row (int): Grid row in the parent frame.
        """
        # Set label
        label = ttk.Label(
            self,
            text="Coefficient of restitution:",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        label.grid(column=0, row=row, sticky="ew", padx=(0, 2))

        # Make entry
        entry_cor = FloatEntry(self, is_positive=True)
        entry_cor.set_value(self.datacontroller.get_cor())
        entry_cor.grid(column=1, row=row, sticky="ew", columnspan=3)

        # Define enter and losefocus functionality
        def set_cor():
            """Validate and apply the coefficient-of-restitution entry."""
            val = entry_cor.get_float()
            if val is None:
                entry_cor.undo_last_change()
                entry_cor.unfocus()
                return

            if (val < 0) or (val > 1):
                entry_cor.flash_invalid()
            else:
                entry_cor.set_value(val)
                entry_cor.unfocus()
                self.datacontroller.set_cor(val)

        entry_cor.bind("<Return>", lambda event: set_cor())
        entry_cor.bind("<FocusOut>", lambda event: entry_cor.undo_last_change())

    def construct_mass_range_setting(self, row):
        """Create lower- and upper-bound controls for particle mass.

        Parameters:
            row (int): Grid row in the parent frame.
        """
        # Set label
        label = ttk.Label(
            self,
            text="Random mass range:",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        label.grid(column=0, row=row, sticky="ew", padx=(0, 2))

        # Make vmin entry
        entry_vmin = FloatEntry(self, is_positive=True)
        entry_vmin.set_value(self.datacontroller.get_mass_range()[0])
        entry_vmin.grid(column=1, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_vmin():
            """Validate and apply the lower mass bound."""
            vmin = entry_vmin.get_float()
            if vmin is None:
                entry_vmin.undo_last_change()
                entry_vmin.unfocus()
                return

            vmax = self.datacontroller.get_mass_range()[1]

            if vmin == 0:
                entry_vmin.flash_invalid()
            elif vmin > vmax:
                entry_vmin.flash_invalid()
            else:
                entry_vmin.set_value(vmin)
                entry_vmin.unfocus()
                self.datacontroller.set_mass_range((vmin, vmax))

        entry_vmin.bind("<Return>", lambda event: set_vmin())
        entry_vmin.bind("<FocusOut>", lambda event: entry_vmin.undo_last_change())

        delimiter_label = ttk.Label(
            self,
            text="to",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        delimiter_label.grid(column=2, row=row, sticky="ew", padx=1)

        # Make vmax entry
        entry_vmax = FloatEntry(self, is_positive=True)
        entry_vmax.set_value(self.datacontroller.get_mass_range()[1])
        entry_vmax.grid(column=3, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_vmax():
            """Validate and apply the upper mass bound."""
            vmax = entry_vmax.get_float()
            if vmax is None:
                entry_vmax.undo_last_change()
                entry_vmax.unfocus()
                return

            vmin = self.datacontroller.get_mass_range()[0]

            if vmax < vmin:
                entry_vmax.flash_invalid()
            else:
                entry_vmax.set_value(vmax)
                entry_vmax.unfocus()
                self.datacontroller.set_mass_range((vmin, vmax))

        entry_vmax.bind("<Return>", lambda event: set_vmax())
        entry_vmax.bind("<FocusOut>", lambda event: entry_vmax.undo_last_change())

    def construct_radius_range_setting(self, row):
        """Create lower- and upper-bound controls for particle radius.

        Parameters:
            row (int): Grid row in the parent frame.
        """
        # Set label
        label = ttk.Label(
            self,
            text="Random radius range:",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        label.grid(column=0, row=row, sticky="ew", padx=(0, 2))

        # Make vmin entry
        entry_vmin = FloatEntry(self, is_positive=True)
        entry_vmin.set_value(self.datacontroller.get_radius_range()[0])
        entry_vmin.grid(column=1, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_vmin():
            """Validate and apply the lower radius bound."""
            vmin = entry_vmin.get_float()
            if vmin is None:
                entry_vmin.undo_last_change()
                entry_vmin.unfocus()
                return

            vmax = self.datacontroller.get_radius_range()[1]

            if vmin == 0:
                entry_vmin.flash_invalid()
            elif vmin > vmax:
                entry_vmin.flash_invalid()
            else:
                entry_vmin.set_value(vmin)
                entry_vmin.unfocus()
                self.datacontroller.set_radius_range((vmin, vmax))

        entry_vmin.bind("<Return>", lambda event: set_vmin())
        entry_vmin.bind("<FocusOut>", lambda event: entry_vmin.undo_last_change())

        delimiter_label = ttk.Label(
            self,
            text="to",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        delimiter_label.grid(column=2, row=row, sticky="ew", padx=1)

        # Make vmax entry
        entry_vmax = FloatEntry(self, is_positive=True)
        entry_vmax.set_value(self.datacontroller.get_radius_range()[1])
        entry_vmax.grid(column=3, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_vmax():
            """Validate and apply the upper radius bound."""
            vmax = entry_vmax.get_float()
            if vmax is None:
                entry_vmax.undo_last_change()
                entry_vmax.unfocus()
                return

            vmin = self.datacontroller.get_radius_range()[0]

            if vmax < vmin:
                entry_vmax.flash_invalid()
            else:
                entry_vmax.set_value(vmax)
                entry_vmax.unfocus()
                self.datacontroller.set_radius_range((vmin, vmax))

        entry_vmax.bind("<Return>", lambda event: set_vmax())
        entry_vmax.bind("<FocusOut>", lambda event: entry_vmax.undo_last_change())

    def construct_speed_range_setting(self, row):
        """Create lower- and upper-bound controls for particle speed.

        Parameters:
            row (int): Grid row in the parent frame.
        """
        # Set label
        label = ttk.Label(
            self,
            text="Random speed range:",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        label.grid(column=0, row=row, sticky="ew", padx=(0, 2))

        # Make vmin entry
        entry_vmin = FloatEntry(self, is_positive=True)
        entry_vmin.set_value(self.datacontroller.get_speed_range()[0])
        entry_vmin.grid(column=1, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_vmin():
            """Validate and apply the lower speed bound."""
            vmin = entry_vmin.get_float()
            if vmin is None:
                entry_vmin.undo_last_change()
                entry_vmin.unfocus()
                return

            vmax = self.datacontroller.get_speed_range()[1]

            if vmin > vmax:
                entry_vmin.flash_invalid()
            else:
                entry_vmin.set_value(vmin)
                entry_vmin.unfocus()
                self.datacontroller.set_speed_range((vmin, vmax))

        entry_vmin.bind("<Return>", lambda event: set_vmin())
        entry_vmin.bind("<FocusOut>", lambda event: entry_vmin.undo_last_change())

        delimiter_label = ttk.Label(
            self,
            text="to",
            font=("TkDefaultFont", 10),
            anchor="w",
        )
        delimiter_label.grid(column=2, row=row, sticky="ew", padx=1)

        # Make vmax entry
        entry_vmax = FloatEntry(self, is_positive=True)
        entry_vmax.set_value(self.datacontroller.get_speed_range()[1])
        entry_vmax.grid(column=3, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_vmax():
            """Validate and apply the upper speed bound."""
            vmax = entry_vmax.get_float()
            if vmax is None:
                entry_vmax.undo_last_change()
                entry_vmax.unfocus()
                return

            vmin = self.datacontroller.get_speed_range()[0]

            if vmax < vmin:
                entry_vmax.flash_invalid()
            else:
                entry_vmax.set_value(vmax)
                entry_vmax.unfocus()
                self.datacontroller.set_speed_range((vmin, vmax))

        entry_vmax.bind("<Return>", lambda event: set_vmax())
        entry_vmax.bind("<FocusOut>", lambda event: entry_vmax.undo_last_change())


class StageControls(ttk.Frame):
    """Controls for gravity and bounding-box settings."""

    def __init__(self, parent, datacontroller: DataController):
        """Initialize stage configuration controls.

        Parameters:
            parent (tk.Widget): Parent Tkinter container.
            datacontroller (DataController): Shared simulation configuration.
        """
        super().__init__(parent)

        self.datacontroller = datacontroller

        header = ttk.Label(
            self,
            text="Stage Settings",
            font=("TkDefaultFont", 12),
            anchor="center",
        )
        header.grid(column=0, row=0, pady=(8, 2), sticky="ew", columnspan=7)

        self.construct_gravity_settings(row=1)
        self.construct_bounding_box_settings(row=2)

        self.columnconfigure(2, weight=1)
        self.columnconfigure(4, weight=1)
        self.columnconfigure(6, weight=1)

    def construct_gravity_settings(self, row):
        """Create controls for the three gravity-vector components.

        Parameters:
            row (int): Grid row in the parent frame.
        """
        # Set label
        label = ttk.Label(
            self,
            text="Gravitational field vector:",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        label.grid(column=0, row=row, sticky="ew", padx=(0, 2))

        # X component
        x_label = ttk.Label(
            self,
            text="x=",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        x_label.grid(column=1, row=row, sticky="ew", padx=1)

        entry_grav_x = FloatEntry(self)
        entry_grav_x.set_value(self.datacontroller.get_gravity()[0])
        entry_grav_x.grid(column=2, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_grav_x():
            """Validate and apply the x component of gravity."""
            grav_x = entry_grav_x.get_float()
            if grav_x is None:
                entry_grav_x.undo_last_change()
                entry_grav_x.unfocus()
                return

            _, grav_y, grav_z = self.datacontroller.get_gravity()

            entry_grav_x.set_value(grav_x)
            entry_grav_x.unfocus()
            self.datacontroller.set_gravity([grav_x, grav_y, grav_z])

        entry_grav_x.bind("<Return>", lambda event: set_grav_x())
        entry_grav_x.bind("<FocusOut>", lambda event: entry_grav_x.undo_last_change())

        # Y component
        y_label = ttk.Label(
            self,
            text="y=",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        y_label.grid(column=3, row=row, sticky="ew", padx=1)

        entry_grav_y = FloatEntry(self)
        entry_grav_y.set_value(self.datacontroller.get_gravity()[1])
        entry_grav_y.grid(column=4, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_grav_y():
            """Validate and apply the y component of gravity."""
            grav_y = entry_grav_y.get_float()
            if grav_y is None:
                entry_grav_y.undo_last_change()
                entry_grav_y.unfocus()
                return

            grav_x, _, grav_z = self.datacontroller.get_gravity()

            entry_grav_y.set_value(grav_y)
            entry_grav_y.unfocus()
            self.datacontroller.set_gravity([grav_x, grav_y, grav_z])

        entry_grav_y.bind("<Return>", lambda event: set_grav_y())
        entry_grav_y.bind("<FocusOut>", lambda event: entry_grav_y.undo_last_change())

        # Z component
        z_label = ttk.Label(
            self,
            text="z=",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        z_label.grid(column=5, row=row, sticky="ew", padx=1)

        entry_grav_z = FloatEntry(self)
        entry_grav_z.set_value(self.datacontroller.get_gravity()[2])
        entry_grav_z.grid(column=6, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_grav_z():
            """Validate and apply the z component of gravity."""
            grav_z = entry_grav_z.get_float()
            if grav_z is None:
                entry_grav_z.undo_last_change()
                entry_grav_z.unfocus()
                return

            grav_x, grav_y, _ = self.datacontroller.get_gravity()

            entry_grav_z.set_value(grav_z)
            entry_grav_z.unfocus()
            self.datacontroller.set_gravity([grav_x, grav_y, grav_z])

        entry_grav_z.bind("<Return>", lambda event: set_grav_z())
        entry_grav_z.bind("<FocusOut>", lambda event: entry_grav_z.undo_last_change())

    def construct_bounding_box_settings(self, row):
        """Create controls for bounding-box width, height, and depth.

        Parameters:
            row (int): Grid row in the parent frame.
        """
        # Set label
        label = ttk.Label(
            self,
            text="Bounding box:",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        label.grid(column=0, row=row, sticky="ew", padx=(0, 2))

        # X component
        x_label = ttk.Label(
            self,
            text="width (x)=",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        x_label.grid(column=1, row=row, sticky="ew", padx=1)

        entry_bbox_x = FloatEntry(self, is_positive=True)
        entry_bbox_x.set_value(self.datacontroller.get_bbox_dims()[0])
        entry_bbox_x.grid(column=2, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_bbox_x():
            """Validate and apply the bounding-box width."""
            bbox_x = entry_bbox_x.get_float()
            if bbox_x is None:
                entry_bbox_x.undo_last_change()
                entry_bbox_x.unfocus()
                return

            _, bbox_y, bbox_z = self.datacontroller.get_bbox_dims()

            entry_bbox_x.set_value(bbox_x)
            entry_bbox_x.unfocus()
            self.datacontroller.set_bbox_dims([bbox_x, bbox_y, bbox_z])

        entry_bbox_x.bind("<Return>", lambda event: set_bbox_x())
        entry_bbox_x.bind("<FocusOut>", lambda event: entry_bbox_x.undo_last_change())

        # Y component
        y_label = ttk.Label(
            self,
            text="height (y)=",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        y_label.grid(column=3, row=row, sticky="ew", padx=1)

        entry_bbox_y = FloatEntry(self, is_positive=True)
        entry_bbox_y.set_value(self.datacontroller.get_bbox_dims()[1])
        entry_bbox_y.grid(column=4, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_bbox_y():
            """Validate and apply the bounding-box height."""
            bbox_y = entry_bbox_y.get_float()
            if bbox_y is None:
                entry_bbox_y.undo_last_change()
                entry_bbox_y.unfocus()
                return

            bbox_x, _, bbox_z = self.datacontroller.get_bbox_dims()

            entry_bbox_y.set_value(bbox_y)
            entry_bbox_y.unfocus()
            self.datacontroller.set_bbox_dims([bbox_x, bbox_y, bbox_z])

        entry_bbox_y.bind("<Return>", lambda event: set_bbox_y())
        entry_bbox_y.bind("<FocusOut>", lambda event: entry_bbox_y.undo_last_change())

        # Z component
        z_label = ttk.Label(
            self,
            text="depth (z)=",
            font=("TkDefaultFont", 10),
            anchor="e",
        )
        z_label.grid(column=5, row=row, sticky="ew", padx=1)

        entry_bbox_z = FloatEntry(self, is_positive=True)
        entry_bbox_z.set_value(self.datacontroller.get_bbox_dims()[2])
        entry_bbox_z.grid(column=6, row=row, sticky="ew")

        # Define enter and losefocus functionality
        def set_bbox_z():
            """Validate and apply the bounding-box depth."""
            bbox_z = entry_bbox_z.get_float()
            if bbox_z is None:
                entry_bbox_z.undo_last_change()
                entry_bbox_z.unfocus()
                return

            bbox_x, bbox_y, _ = self.datacontroller.get_bbox_dims()

            entry_bbox_z.set_value(bbox_z)
            entry_bbox_z.unfocus()
            self.datacontroller.set_bbox_dims([bbox_x, bbox_y, bbox_z])

        entry_bbox_z.bind("<Return>", lambda event: set_bbox_z())
        entry_bbox_z.bind("<FocusOut>", lambda event: entry_bbox_z.undo_last_change())


class Simulation(ParticleSim):
    """Generate and run a ParticleSim instance from GUI settings."""

    def __init__(self, datacontroller: DataController):
        """Initialize the simulation using controller settings.

        Parameters:
            datacontroller (DataController): Configured particle and stage settings.
        """
        super().__init__()

        self.datacontroller = datacontroller

        width, height, depth = datacontroller.get_bbox_dims()
        self.set_boundaries(width, height, depth)
        self.set_gravity(datacontroller.get_gravity())
        self.set_cor(datacontroller.get_cor())

        self.generate_particles()

    def generate_particles(self):
        """Create particles with random positions, velocities, masses, and radii."""
        N = self.datacontroller.get_n_particles()
        vmin, vmax = self.datacontroller.get_speed_range()
        mmin, mmax = self.datacontroller.get_mass_range()
        rmin, rmax = self.datacontroller.get_radius_range()

        width, height, depth = self.dims

        particles = []
        for _ in range(N):
            speed = rand_arange(vmin, vmax)
            mass = rand_arange(mmin, mmax)
            radius = rand_arange(rmin, rmax)

            velocity = speed * rand_unit_vector()
            position = np.array(
                [
                    rand_arange(radius / 2, width - radius / 2),
                    rand_arange(radius / 2, height - radius / 2),
                    rand_arange(radius / 2, depth - radius / 2),
                ]
            )

            particles.append(
                Particle(position=position, velocity=velocity, mass=mass, radius=radius)
            )

        self.add_particles(particles)


class SimulationDisplay:
    """Render a particle simulation in a Pygame window.

    Attributes:
        particlesim (ParticleSim): Simulation whose state is displayed.
        screen (pygame.Surface): Window surface used for rendering.
        clock (pygame.time.Clock): Clock used to limit the frame rate.
        fps (int): Target frames per second.
    """

    def __init__(
        self,
        particlesim: ParticleSim,
        fps: int = 60,
        windowtitle: str = "Particle Simulation",
    ):
        """Initialize the display window and its frame-rate limiter.

        Parameters:
            particlesim (ParticleSim): Simulation to render.
            fps (int): Target frame rate. Defaults to 60.
            windowtitle (str): Window caption. Defaults to "Particle Simulation".
        """
        self.particlesim = particlesim

        self.screen = pygame.display.set_mode(tuple(10 * self.particlesim.dims[0:2]))
        pygame.display.set_caption(windowtitle)
        self.clock = pygame.time.Clock()

        self.set_fps(fps)

    def set_fps(self, fps):
        """Set the target frame rate.

        Parameters:
            fps (int): Positive number of frames per second.
        """
        if not isinstance(fps, (int, np.integer)):
            raise TypeError(f"Expected integer, got {type(fps)}.")

        if fps < 1:
            raise ValueError("Expected value greater than 0.")

        self.fps = int(fps)

    def run(self):
        """Run the event, simulation-update, and rendering loop until the window closes."""
        running = True
        while running:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            # Update simulation
            self.particlesim.update_state(dt=1 / self.fps)

            # Render
            self.screen.fill((255, 255, 255))

            m_max = max([P.mass for P in self.particlesim.particles])
            for particle in self.particlesim.particles:
                # Draw particle (project 3D position to 2D, using x-y plane)
                x = int(10 * particle.position[0])
                y = self.screen.get_height() - 1 - int(10 * particle.position[1])
                radius = int(10 * particle.radius)
                pygame.draw.circle(
                    self.screen,
                    (0, 0, int((1 - particle.mass / m_max) * 255)),
                    (x, y),
                    radius,
                )

            pygame.display.flip()
            self.clock.tick(self.fps)


if __name__ == "__main__":
    main()

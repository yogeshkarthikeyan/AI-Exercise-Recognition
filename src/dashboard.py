import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import time
import numpy as np
from workout_history import save_workout
from tkinter import messagebox
from recognition_engine import RecognitionEngine
import customtkinter as ctk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg
)
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")
BACKGROUND = "#101318"
CARD_COLOR = "#1c222c"
ACCENT = "#36d399"
TEXT_SECONDARY = "#94a3b8"
EXERCISES = {
    "bicep_curl": "Bicep Curl",
    "shoulder_press": "Shoulder Press",
    "lateral_raise": "Lateral Raise"
}
class FitnessDashboard(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("AI Fitness Tracker")
        self.geometry("1200x850")
        self.minsize(950, 750)
        self.configure(fg_color=BACKGROUND)
        self.running = False
        self.start_time = None
        self.workout_duration = 0
        self.engine = RecognitionEngine()
        self.rep_counts = {
            exercise: 0
            for exercise in EXERCISES
        }
        self.exercise_labels = {}
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self.create_header()
        self.create_statistics()
        self.create_main_content()
        self.create_controls()
        self.update_timer()
        self.update_dashboard()
        self.protocol("WM_DELETE_WINDOW", self.close_dashboard)

    def create_header(self):
        header = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        header.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=25,
            pady=(20, 10)
        )
        header.grid_columnconfigure(0, weight=1)
        title = ctk.CTkLabel(
            header,
            text="AI FITNESS TRACKER",
            font=("Arial", 28, "bold"),
            text_color=ACCENT
        )
        title.grid(
            row=0,
            column=0,
            sticky="w"
        )
        subtitle = ctk.CTkLabel(
            header,
            text="Intelligent Exercise Recognition",
            font=("Arial", 14),
            text_color=TEXT_SECONDARY
        )
        subtitle.grid(
            row=1,
            column=0,
            sticky="w"
        )
        self.connection_label = ctk.CTkLabel(
            header,
            text="● Disconnected",
            font=("Arial", 14, "bold"),
            text_color="#ef4444"
        )
        self.connection_label.grid(
            row=0,
            column=1,
            rowspan=2,
            padx=10
        )

    def create_stat_card(
        self,
        parent,
        column,
        title,
        value
    ):
        card = ctk.CTkFrame(
            parent,
            fg_color=CARD_COLOR,
            corner_radius=15
        )
        card.grid(
            row=0,
            column=column,
            sticky="nsew",
            padx=6,
            pady=5
        )
        ctk.CTkLabel(
            card,
            text=title,
            font=("Arial", 13),
            text_color=TEXT_SECONDARY
        ).pack(pady=(15, 3))
        value_label = ctk.CTkLabel(
            card,
            text=value,
            font=("Arial", 30, "bold"),
            text_color=ACCENT
        )
        value_label.pack(pady=(0, 15))
        return value_label

    def create_statistics(self):
        stats = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        stats.grid(
            row=1,
            column=0,
            sticky="ew",
            padx=19,
            pady=10
        )
        for i in range(4):
            stats.grid_columnconfigure(i, weight=1)
        self.current_exercise_label = (
            self.create_stat_card(
                stats, 0,
                "CURRENT EXERCISE",
                "Idle"
            )
        )
        self.total_reps_label = (
            self.create_stat_card(
                stats, 1,
                "TOTAL REPS",
                "0"
            )
        )
        self.duration_label = (
            self.create_stat_card(
                stats, 2,
                "WORKOUT DURATION",
                "00:00"
            )
        )
        self.sample_rate_label = (
            self.create_stat_card(
                stats, 3,
                "SAMPLE RATE",
                "-- Hz"
            )
        )

    def create_main_content(self):
        content = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        content.grid(
            row=2,
            column=0,
            sticky="nsew",
            padx=25,
            pady=10
        )
        content.grid_columnconfigure(0, weight=1)
        content.grid_columnconfigure(1, weight=3)
        content.grid_rowconfigure(0, weight=1)
        self.create_workout_panel(content)
        self.create_graph_panel(content)

    def create_workout_panel(self, parent):
        panel = ctk.CTkFrame(
            parent,
            fg_color=CARD_COLOR,
            corner_radius=15
        )
        panel.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )
        ctk.CTkLabel(
            panel,
            text="WORKOUT BREAKDOWN",
            font=("Arial", 17, "bold")
        ).pack(pady=20)
        for key, name in EXERCISES.items():
            exercise_card = ctk.CTkFrame(
                panel,
                fg_color=BACKGROUND,
                corner_radius=12
            )
            exercise_card.pack(
                fill="x",
                padx=15,
                pady=8
            )
            ctk.CTkLabel(
                exercise_card,
                text=name,
                font=("Arial", 16)
            ).pack(pady=(12, 0))
            count_label = ctk.CTkLabel(
                exercise_card,
                text="0",
                font=("Arial", 38, "bold"),
                text_color=ACCENT
            )
            count_label.pack()
            ctk.CTkLabel(
                exercise_card,
                text="repetitions",
                text_color=TEXT_SECONDARY
            ).pack(pady=(0, 12))
            self.exercise_labels[key] = count_label
        ctk.CTkLabel(
            panel,
            text="MODEL INFORMATION",
            font=("Arial", 15, "bold")
        ).pack(pady=(25, 5))
        ctk.CTkLabel(
            panel,
            text="Support Vector Machine\n"
                 "48 statistical features\n"
                 "98.68% offline test accuracy",
            font=("Arial", 13),
            text_color=TEXT_SECONDARY,
            justify="center"
        ).pack(pady=(0, 15))

    def create_graph_panel(self, parent):
        panel = ctk.CTkFrame(
            parent,
            fg_color=CARD_COLOR,
            corner_radius=15
        )
        panel.grid(
            row=0,
            column=1,
            sticky="nsew"
        )
        ctk.CTkLabel(
            panel,
            text="LIVE MOTION SIGNALS",
            font=("Arial", 17, "bold")
        ).pack(pady=(15, 0))
        self.figure = Figure(
            figsize=(8, 5),
            dpi=100,
            facecolor=CARD_COLOR
        )
        self.accel_ax = self.figure.add_subplot(211)
        self.gyro_ax = self.figure.add_subplot(212)
        self.configure_graph(
            self.accel_ax,
            "Accelerometer",
            "Acceleration (g)",
            (-2, 2)
        )
        self.configure_graph(
            self.gyro_ax,
            "Gyroscope",
            "Angular velocity (deg/s)",
            (-300, 300)
        )
        self.accel_lines = []
        self.gyro_lines = []
        colors = [
            "#36d399",
            "#60a5fa",
            "#fbbf24"
        ]
        for i, axis in enumerate(["X", "Y", "Z"]):
            accel_line, = self.accel_ax.plot(
                [],
                [],
                color=colors[i],
                label=axis,
                linewidth=1.5
            )
            gyro_line, = self.gyro_ax.plot(
                [],
                [],
                color=colors[i],
                label=axis,
                linewidth=1.5
            )
            self.accel_lines.append(accel_line)
            self.gyro_lines.append(gyro_line)
        for ax in [self.accel_ax, self.gyro_ax]:
            ax.legend(
                loc="upper right",
                facecolor=CARD_COLOR,
                labelcolor="white",
                edgecolor="#343c48"
            )
        self.figure.tight_layout(pad=2)
        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=panel
        )
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )

    def configure_graph(
        self,
        ax,
        title,
        ylabel,
        ylim
    ):
        ax.set_facecolor(BACKGROUND)
        ax.set_title(
            title,
            color="white",
            fontsize=12
        )
        ax.set_xlabel(
            "Time (seconds)",
            color=TEXT_SECONDARY
        )
        ax.set_ylabel(
            ylabel,
            color=TEXT_SECONDARY
        )
        ax.set_xlim(0, 5)
        ax.set_ylim(*ylim)
        ax.tick_params(
            colors=TEXT_SECONDARY
        )
        ax.grid(
            alpha=0.15,
            color="white"
        )
        for spine in ax.spines.values():
            spine.set_color("#343c48")

    def create_controls(self):
        controls = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        controls.grid(
            row=3,
            column=0,
            sticky="ew",
            padx=25,
            pady=(10, 20)
        )
        for i in range(3):
            controls.grid_columnconfigure(i, weight=1)
        self.start_button = ctk.CTkButton(
            controls,
            text="START WORKOUT",
            font=("Arial", 15, "bold"),
            height=45,
            fg_color="#16875e",
            hover_color="#126b4b",
            command=self.start_workout
        )
        self.start_button.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=5
        )
        self.stop_button = ctk.CTkButton(
            controls,
            text="STOP WORKOUT",
            font=("Arial", 15, "bold"),
            height=45,
            fg_color="#b91c1c",
            hover_color="#991b1b",
            command=self.stop_workout,
            state="disabled"
        )
        self.stop_button.grid(
            row=0,
            column=1,
            sticky="ew",
            padx=5
        )
        self.reset_button = ctk.CTkButton(
            controls,
            text="RESET",
            font=("Arial", 15, "bold"),
            height=45,
            fg_color="#374151",
            hover_color="#4b5563",
            command=self.reset_workout
        )
        self.reset_button.grid(
            row=0,
            column=2,
            sticky="ew",
            padx=5
        )

    def start_workout(self):
        if self.running or self.engine.is_running():
            return
        self.reset_workout()
        if not self.engine.start():
            return
        self.running = True
        self.start_time = time.monotonic()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.reset_button.configure(state="disabled")
        self.connection_label.configure(
            text="● Connecting...",
            text_color="#fbbf24"
        )

    def finish_stop(self):
        if self.engine.is_running():
            self.after(100, self.finish_stop)
            return
        snapshot = self.engine.get_snapshot()
        self.rep_counts = snapshot["rep_counts"]
        for exercise, count in self.rep_counts.items():
            self.exercise_labels[exercise].configure(
                text=str(count)
            )
        total_reps = sum(self.rep_counts.values())
        self.total_reps_label.configure(
            text=str(total_reps)
        )
        self.start_button.configure(state="normal")
        self.reset_button.configure(state="normal")
        self.current_exercise_label.configure(text="Idle")
        self.sample_rate_label.configure(text="-- Hz")
        self.connection_label.configure(
            text="● Disconnected",
            text_color="#ef4444"
        )
        if snapshot["error"]:
            self.connection_label.configure(text="● Connection Error", text_color="#ef4444")
            messagebox.showerror(
                "Connection Error",
                snapshot["error"]
            )
            return
        if total_reps == 0:
            return
        try:
            save_workout(
                self.rep_counts,
                self.workout_duration
            )
        except OSError as error:
            messagebox.showerror(
                "Save Error",
                str(error)
            )
            return
        minutes, seconds = divmod(
            int(self.workout_duration),
            60
        )
        messagebox.showinfo(
            "Workout Complete",
            f"WORKOUT SUMMARY\n\n"
            f"Bicep Curls: "
            f"{self.rep_counts['bicep_curl']}\n"
            f"Shoulder Presses: "
            f"{self.rep_counts['shoulder_press']}\n"
            f"Lateral Raises: "
            f"{self.rep_counts['lateral_raise']}\n\n"
            f"Total Reps: {total_reps}\n"
            f"Duration: {minutes:02d}:{seconds:02d}\n\n"
            f"Workout saved successfully!"
        )

    def stop_workout(self):
        if not self.running:
            return
        if self.start_time is not None:
            self.workout_duration = (
                time.monotonic() - self.start_time
            )
        minutes, seconds = divmod(int(self.workout_duration), 60)
        self.duration_label.configure(text=f"{minutes:02d}:{seconds:02d}")
        self.running = False
        self.engine.stop()
        self.stop_button.configure(state="disabled")
        self.connection_label.configure(
            text="● Disconnecting...",
            text_color="#fbbf24"
        )
        self.finish_stop()

    def reset_workout(self):
        if self.engine.is_running():
            return
        self.engine.reset()
        self.running = False
        self.start_time = None
        self.workout_duration = 0
        for exercise in self.rep_counts:
            self.rep_counts[exercise] = 0
            self.exercise_labels[exercise].configure(text="0")
        self.total_reps_label.configure(text="0")
        self.duration_label.configure(text="00:00")
        self.current_exercise_label.configure(text="Idle")
        self.sample_rate_label.configure(text="-- Hz")
        self.connection_label.configure(
            text="● Disconnected", text_color="#ef4444"
        )
        for line in self.accel_lines + self.gyro_lines:
            line.set_data([], [])
        self.canvas.draw_idle()


    def update_timer(self):
        if self.running and self.start_time is not None:
            elapsed = int(
                time.monotonic() - self.start_time
            )
            minutes, seconds = divmod(elapsed, 60)
            self.duration_label.configure(
                text=f"{minutes:02d}:{seconds:02d}"
            )
        self.after(200, self.update_timer)

    def update_dashboard(self):
        if self.running:
            snapshot = self.engine.get_snapshot()
            if snapshot["error"]:
                self.stop_workout()
                self.connection_label.configure(
                    text="● Connection Error",
                    text_color="#ef4444"
                )
                print(snapshot["error"])
            else:
                if snapshot["connected"]:
                    self.connection_label.configure(
                        text="● Connected",
                        text_color=ACCENT
                    )
                exercise = snapshot["exercise"]
                exercise_name = exercise.replace(
                    "_", " "
                ).title()
                self.current_exercise_label.configure(
                    text=exercise_name
                )
                self.rep_counts = snapshot["rep_counts"]
                for exercise, count in self.rep_counts.items():
                    self.exercise_labels[exercise].configure(
                        text=str(count)
                    )
                self.total_reps_label.configure(
                    text=str(sum(self.rep_counts.values()))
                )
                sample_rate = snapshot["sample_rate"]
                self.sample_rate_label.configure(
                    text=f"{sample_rate:.1f} Hz"
                )
                graph_data = snapshot["graph_data"]
                if len(graph_data) >= 2:
                    data = np.array(graph_data)
                    timestamps = (
                        data[:, 0] - data[0, 0]
                    ) / 1000
                    for i in range(3):
                        self.accel_lines[i].set_data(
                            timestamps,
                            data[:, i + 1]
                        )
                        self.gyro_lines[i].set_data(
                            timestamps,
                            data[:, i + 4]
                        )
                    self.accel_ax.set_xlim(
                        0,
                        max(5, timestamps[-1])
                    )
                    self.gyro_ax.set_xlim(
                        0,
                        max(5, timestamps[-1])
                    )
                    self.canvas.draw_idle()
        self.after(200, self.update_dashboard)

    def close_dashboard(self):
        self.running = False
        self.engine.stop()
        if self.engine.is_running():
            self.after(100, self.close_dashboard)
            return
        self.destroy()
if __name__ == "__main__":
    app = FitnessDashboard()
    app.mainloop()

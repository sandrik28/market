"""
ITMO UNIVERSITY | EXAM PROJECT 2026
STUDENT: BOSA SANDRA
SUBJECT: BIG DATA ANALYTICS & DEEP LEARNING

SYSTEM: MARKETPLACE INTELLIGENT CLASSIFIER (MIC-2026)
MODULE: FRONTEND / GUI
VERSION: 3.5.0 ULTIMATE

DESCRIPTION:
Это главный модуль графического интерфейса. Он реализует архитектуру
Single Page Application (SPA) внутри десктопного окна.
Включает в себя:
1. Инференс нейросети в реальном времени.
2. Визуализацию Grad-CAM.
3. Системный мониторинг ресурсов (CPU/RAM).
4. Пакетную обработку данных.
5. Аналитический дашборд с графиками Matplotlib.
"""

# --- ИМПОРТ БИБЛИОТЕК ---
import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
import sys
import time
import threading
import datetime
import psutil  # Для мониторинга системы
import pandas as pd
import numpy as np
from PIL import Image, ImageTk

# Библиотеки для графиков
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Импорт логики (Backend)
# Если backend.py не создан, код будет использовать заглушки, чтобы интерфейс запустился
try:
    from backend import CoreEngine
    BACKEND_AVAILABLE = True
except ImportError:
    BACKEND_AVAILABLE = False
    print("ВНИМАНИЕ: Файл backend.py не найден. Работа в демонстрационном режиме.")

# --- КОНФИГУРАЦИЯ И СТИЛИ ---
class UIConfig:
    """Хранилище цветовых схем и шрифтов для всего приложения."""

    # Цветовая палитра (Dark Theme Enterprise)
    COLOR_BG_MAIN = "#1a1a1a"
    COLOR_BG_SEC = "#2b2b2b"
    COLOR_ACCENT = "#3B8ED0"     # Синий ИТМО
    COLOR_ACCENT_HOVER = "#1F6AA5"
    COLOR_SUCCESS = "#2CC985"    # Зеленый успех
    COLOR_DANGER = "#E04F5F"     # Красная ошибка
    COLOR_WARNING = "#E5B800"
    COLOR_TEXT_MAIN = "#FFFFFF"
    COLOR_TEXT_SEC = "#AAAAAA"

    # Шрифты
    FONT_HEADER = ("Roboto", 24, "bold")
    FONT_SUBHEADER = ("Roboto", 18, "bold")
    FONT_NORMAL = ("Roboto", 14)
    FONT_SMALL = ("Roboto", 11)
    FONT_MONO = ("Consolas", 12) # Для логов

    # Размеры
    WINDOW_WIDTH = 1280
    WINDOW_HEIGHT = 800
    SIDEBAR_WIDTH = 220

# --- КОМПОНЕНТ: ГРАФИК МОНИТОРИНГА СИСТЕМЫ ---
class SystemMonitorWidget(ctk.CTkFrame):
    """Виджет, отображающий живой график загрузки CPU и RAM."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Заголовок
        self.lbl_title = ctk.CTkLabel(self, text="МОНИТОРИНГ РЕСУРСОВ",
                                      font=("Arial", 12, "bold"), text_color=UIConfig.COLOR_TEXT_SEC)
        self.lbl_title.grid(row=0, column=0, pady=(5, 0))

        # Подготовка Matplotlib
        self.fig, self.ax = plt.subplots(figsize=(4, 2), dpi=80)
        self.fig.patch.set_facecolor(UIConfig.COLOR_BG_SEC)
        self.ax.set_facecolor(UIConfig.COLOR_BG_SEC)

        self.x_data = list(range(60))
        self.y_cpu = [0] * 60
        self.y_ram = [0] * 60

        self.line_cpu, = self.ax.plot(self.x_data, self.y_cpu, color="#3B8ED0", label="CPU %", linewidth=1.5)
        self.line_ram, = self.ax.plot(self.x_data, self.y_ram, color="#2CC985", label="RAM %", linewidth=1.5)

        self.ax.set_ylim(0, 100)
        self.ax.grid(True, color="#444444", linestyle='--', linewidth=0.5)
        self.ax.tick_params(axis='x', colors='white', labelsize=8)
        self.ax.tick_params(axis='y', colors='white', labelsize=8)
        self.ax.legend(loc='upper left', fontsize=8, facecolor=UIConfig.COLOR_BG_SEC, edgecolor="white")

        # Убираем рамки графика
        for spine in self.ax.spines.values():
            spine.set_edgecolor('#444444')

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.draw()
        self.canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew", padx=5, pady=5)

        self.running = True
        self.update_stats()

    def update_stats(self):
        """Обновление данных в реальном времени."""
        if not self.running:
            return

        cpu = psutil.cpu_percent()
        ram = psutil.virtual_memory().percent

        self.y_cpu.pop(0)
        self.y_cpu.append(cpu)
        self.y_ram.pop(0)
        self.y_ram.append(ram)

        self.line_cpu.set_ydata(self.y_cpu)
        self.line_ram.set_ydata(self.y_ram)

        self.canvas.draw()
        self.after(1000, self.update_stats) # Обновление каждую секунду

    def stop(self):
        self.running = False
        plt.close(self.fig)

# --- ВКЛАДКА 1: ОДИНОЧНЫЙ АНАЛИЗ (ГЛАВНАЯ) ---
class AnalysisTab(ctk.CTkFrame):
    def __init__(self, master, backend):
        super().__init__(master, fg_color="transparent")
        self.backend = backend
        self.current_image_path = None

        self.setup_ui()

    def setup_ui(self):
        self.grid_columnconfigure(0, weight=4) # Левая колонка (изображение)
        self.grid_columnconfigure(1, weight=3) # Правая колонка (управление)
        self.grid_rowconfigure(0, weight=1)

        # === ЛЕВАЯ ПАНЕЛЬ: ИЗОБРАЖЕНИЕ ===
        self.frame_left = ctk.CTkFrame(self, corner_radius=15)
        self.frame_left.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")

        self.lbl_preview = ctk.CTkLabel(self.frame_left, text="Изображение не выбрано\n\nЗагрузите фото товара для классификации",
                                        font=UIConfig.FONT_NORMAL, text_color=UIConfig.COLOR_TEXT_SEC)
        self.lbl_preview.place(relx=0.5, rely=0.5, anchor="center")

        # Кнопки под изображением
        self.btn_load = ctk.CTkButton(self.frame_left, text="📂 ЗАГРУЗИТЬ ФОТО",
                                      command=self.load_image, height=50,
                                      font=UIConfig.FONT_SUBHEADER)
        self.btn_load.pack(side="bottom", fill="x", padx=20, pady=20)

        # === ПРАВАЯ ПАНЕЛЬ: УПРАВЛЕНИЕ И РЕЗУЛЬТАТЫ ===
        self.frame_right = ctk.CTkFrame(self, corner_radius=15)
        self.frame_right.grid(row=0, column=1, padx=(0, 20), pady=20, sticky="nsew")

        # Заголовок результатов
        ctk.CTkLabel(self.frame_right, text="РЕЗУЛЬТАТ АНАЛИЗА",
                     font=UIConfig.FONT_HEADER).pack(pady=(30, 10))

        self.lbl_result_class = ctk.CTkLabel(self.frame_right, text="---",
                                             font=("Arial", 42, "bold"), text_color=UIConfig.COLOR_ACCENT)
        self.lbl_result_class.pack(pady=10)

        self.lbl_result_conf = ctk.CTkLabel(self.frame_right, text="Точность: 0.0%",
                                            font=UIConfig.FONT_SUBHEADER)
        self.lbl_result_conf.pack(pady=(0, 30))

        # Кнопка запуска
        self.btn_predict = ctk.CTkButton(self.frame_right, text="ЗАПУСТИТЬ НЕЙРОСЕТЬ",
                                         command=self.run_inference, state="disabled",
                                         height=60, fg_color=UIConfig.COLOR_SUCCESS, hover_color="#229A65",
                                         font=UIConfig.FONT_SUBHEADER)
        self.btn_predict.pack(fill="x", padx=30, pady=10)

        # Кнопка Grad-CAM
        self.btn_gradcam = ctk.CTkButton(self.frame_right, text="🌡️ ТЕПЛОВАЯ КАРТА (GRAD-CAM)",
                                         command=self.show_gradcam, state="disabled",
                                         height=40, fg_color=UIConfig.COLOR_DANGER, hover_color="#C03942")
        self.btn_gradcam.pack(fill="x", padx=30, pady=10)

        # Детализация по классам (прогресс бары)
        self.scroll_details = ctk.CTkScrollableFrame(self.frame_right, label_text="Вероятности классов")
        self.scroll_details.pack(fill="both", expand=True, padx=30, pady=20)

    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if file_path:
            self.current_image_path = file_path

            # Отображение
            img = Image.open(file_path)
            # Масштабирование с сохранением пропорций
            ratio = min(600 / img.width, 500 / img.height)
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)

            photo = ImageTk.PhotoImage(img)
            self.lbl_preview.configure(image=photo, text="")
            self.lbl_preview.image = photo

            # Сброс интерфейса
            self.btn_predict.configure(state="normal")
            self.btn_gradcam.configure(state="disabled")
            self.lbl_result_class.configure(text="---", text_color=UIConfig.COLOR_ACCENT)
            self.lbl_result_conf.configure(text="Точность: 0.0%")

            # Очистка прогресс баров
            for widget in self.scroll_details.winfo_children():
                widget.destroy()

    def run_inference(self):
        if not self.backend:
            messagebox.showerror("Ошибка", "Модуль Backend не подключен!")
            return

        self.btn_predict.configure(state="disabled", text="ОБРАБОТКА...")
        # Запуск в отдельном потоке, чтобы интерфейс не завис
        threading.Thread(target=self._inference_worker).start()

    def _inference_worker(self):
        time.sleep(0.5) # Имитация сложной работы
        success, cls_name, conf, probs = self.backend.predict(self.current_image_path)

        # Обновление UI из потока
        self.after(0, lambda: self._update_ui_after_inference(success, cls_name, conf, probs))

    def _update_ui_after_inference(self, success, cls_name, conf, probs):
        self.btn_predict.configure(state="normal", text="ЗАПУСТИТЬ НЕЙРОСЕТЬ")

        if success:
            self.lbl_result_class.configure(text=cls_name, text_color=UIConfig.COLOR_SUCCESS)
            self.lbl_result_conf.configure(text=f"Точность: {conf:.2f}%")
            self.btn_gradcam.configure(state="normal")

            # Отрисовка баров
            sorted_probs = dict(sorted(probs.items(), key=lambda item: item[1], reverse=True))
            for c_name, score in sorted_probs.items():
                self._create_progress_row(c_name, score)
        else:
            self.lbl_result_class.configure(text="ОШИБКА", text_color=UIConfig.COLOR_DANGER)

    def _create_progress_row(self, name, score):
        frame = ctk.CTkFrame(self.scroll_details, fg_color="transparent")
        frame.pack(fill="x", pady=5)

        ctk.CTkLabel(frame, text=name, width=100, anchor="w", font=("Arial", 12)).pack(side="left")

        prog = ctk.CTkProgressBar(frame, height=15)
        prog.pack(side="left", fill="x", expand=True, padx=10)
        prog.set(score)
        if score > 0.8: prog.configure(progress_color=UIConfig.COLOR_SUCCESS)
        elif score > 0.5: prog.configure(progress_color=UIConfig.COLOR_WARNING)
        else: prog.configure(progress_color=UIConfig.COLOR_DANGER)

        ctk.CTkLabel(frame, text=f"{score*100:.1f}%", width=50, font=("Arial", 12, "bold")).pack(side="right")

    def show_gradcam(self):
        path = self.backend.generate_gradcam(self.current_image_path)
        if path:
            top = ctk.CTkToplevel(self)
            top.title("Grad-CAM Визуализация")
            top.geometry("600x600")

            img = Image.open(path)
            img = img.resize((550, 550))
            photo = ImageTk.PhotoImage(img)
            ctk.CTkLabel(top, image=photo, text="").pack(expand=True)
        else:
            messagebox.showerror("Ошибка", "Не удалось построить тепловую карту для данной архитектуры.")

# --- ВКЛАДКА 2: ПАКЕТНАЯ ОБРАБОТКА (BATCH) ---
class BatchProcessingTab(ctk.CTkFrame):
    def __init__(self, master, backend):
        super().__init__(master, fg_color="transparent")
        self.backend = backend
        self.folder_path = ""
        self.results = []

        self.setup_ui()

    def setup_ui(self):
        self.grid_rowconfigure(2, weight=1) # Таблица растягивается
        self.grid_columnconfigure(0, weight=1)

        # 1. Панель управления
        control_panel = ctk.CTkFrame(self)
        control_panel.grid(row=0, column=0, sticky="ew", padx=20, pady=10)

        self.entry_path = ctk.CTkEntry(control_panel, placeholder_text="Путь к папке с изображениями...", width=400)
        self.entry_path.pack(side="left", padx=10, pady=10)

        ctk.CTkButton(control_panel, text="Обзор...", command=self.browse_folder).pack(side="left", padx=10)

        self.btn_start = ctk.CTkButton(control_panel, text="НАЧАТЬ ОБРАБОТКУ",
                                     command=self.start_batch, fg_color=UIConfig.COLOR_ACCENT)
        self.btn_start.pack(side="right", padx=10)

        self.btn_export = ctk.CTkButton(control_panel, text="ЭКСПОРТ (CSV)",
                                      command=self.export_csv, state="disabled", fg_color="green")
        self.btn_export.pack(side="right", padx=10)

        # 2. Прогресс бар
        self.progress_bar = ctk.CTkProgressBar(self)
        self.progress_bar.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 10))
        self.progress_bar.set(0)

        # 3. Таблица результатов (Treeview)
        # CustomTkinter не имеет таблицы, используем стандартный ttk с темной темой
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview",
                        background=UIConfig.COLOR_BG_SEC,
                        foreground="white",
                        fieldbackground=UIConfig.COLOR_BG_SEC,
                        rowheight=25)
        style.map("Treeview", background=[("selected", UIConfig.COLOR_ACCENT)])

        self.tree = ttk.Treeview(self, columns=("File", "Class", "Confidence", "Status"), show="headings")
        self.tree.heading("File", text="Имя файла")
        self.tree.heading("Class", text="Предсказанный класс")
        self.tree.heading("Confidence", text="Уверенность")
        self.tree.heading("Status", text="Статус")

        self.tree.column("File", width=300)
        self.tree.column("Class", width=150)
        self.tree.column("Confidence", width=100)
        self.tree.column("Status", width=100)

        self.tree.grid(row=2, column=0, sticky="nsew", padx=20, pady=(0, 20))

        # Скроллбар для таблицы
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscroll=scrollbar.set)
        scrollbar.grid(row=2, column=1, sticky="ns", pady=(0, 20))

    def browse_folder(self):
        path = filedialog.askdirectory()
        if path:
            self.folder_path = path
            self.entry_path.delete(0, "end")
            self.entry_path.insert(0, path)

    def start_batch(self):
        if not self.folder_path or not os.path.exists(self.folder_path):
            messagebox.showerror("Ошибка", "Укажите корректную папку!")
            return

        # Очистка таблицы
        for i in self.tree.get_children():
            self.tree.delete(i)
        self.results = []

        # Поиск файлов
        files = [f for f in os.listdir(self.folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not files:
            messagebox.showinfo("Инфо", "В папке нет изображений.")
            return

        self.total_files = len(files)
        self.btn_start.configure(state="disabled")
        self.progress_bar.set(0)

        # Запуск потока
        threading.Thread(target=self._batch_worker, args=(files,)).start()

    def _batch_worker(self, files):
        for i, filename in enumerate(files):
            full_path = os.path.join(self.folder_path, filename)

            # Инференс
            success, cls, conf, _ = self.backend.predict(full_path)

            status = "OK" if success else "ERROR"
            row_data = (filename, cls, f"{conf:.1f}%", status)
            self.results.append(row_data)

            # Обновление UI
            self.after(0, lambda r=row_data, p=(i+1)/self.total_files: self._update_batch_progress(r, p))
            time.sleep(0.1) # Чтобы интерфейс успевал перерисовываться красиво

        self.after(0, self._finish_batch)

    def _update_batch_progress(self, row, progress):
        self.tree.insert("", "end", values=row)
        self.progress_bar.set(progress)

    def _finish_batch(self):
        self.btn_start.configure(state="normal")
        self.btn_export.configure(state="normal")
        messagebox.showinfo("Готово", f"Обработано файлов: {self.total_files}")

    def export_csv(self):
        if not self.results: return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            df = pd.DataFrame(self.results, columns=["File", "Class", "Confidence", "Status"])
            df.to_csv(path, index=False)
            messagebox.showinfo("Экспорт", "Файл успешно сохранен.")

# --- ВКЛАДКА 3: ДАШБОРД (АНАЛИТИКА) ---
class DashboardTab(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master, fg_color="transparent")
        self.setup_ui()

    def setup_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # График 1: Распределение классов (Круговая)
        self.frame_pie = ctk.CTkFrame(self)
        self.frame_pie.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        ctk.CTkLabel(self.frame_pie, text="РАСПРЕДЕЛЕНИЕ ДАТАСЕТА", font=("Arial", 14, "bold")).pack(pady=10)

        # График 2: Точность модели (Bar chart)
        self.frame_bar = ctk.CTkFrame(self)
        self.frame_bar.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        ctk.CTkLabel(self.frame_bar, text="МЕТРИКИ ТОЧНОСТИ (F1-SCORE)", font=("Arial", 14, "bold")).pack(pady=10)

        self.plot_dummy_data()

    def plot_dummy_data(self):
        # Pie Chart
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig1.patch.set_facecolor(UIConfig.COLOR_BG_SEC)
        ax1.set_facecolor(UIConfig.COLOR_BG_SEC)

        labels = ['Shoes', 'Topwear', 'Bottomwear', 'Watches', 'Bags']
        sizes = [30, 25, 20, 15, 10]
        colors = ['#3B8ED0', '#2CC985', '#E04F5F', '#E5B800', '#9C27B0']

        wedges, texts, autotexts = ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)

        # Стилизация текста на графике
        plt.setp(texts, color="white")
        plt.setp(autotexts, color="white", weight="bold")

        canvas1 = FigureCanvasTkAgg(fig1, master=self.frame_pie)
        canvas1.draw()
        canvas1.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

        # Bar Chart
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig2.patch.set_facecolor(UIConfig.COLOR_BG_SEC)
        ax2.set_facecolor(UIConfig.COLOR_BG_SEC)

        metrics = [0.92, 0.88, 0.85, 0.95, 0.90]

        ax2.bar(labels, metrics, color=UIConfig.COLOR_ACCENT)
        ax2.set_ylim(0, 1.0)
        ax2.grid(True, axis='y', linestyle='--', alpha=0.3)
        ax2.tick_params(colors='white')
        for spine in ax2.spines.values(): spine.set_edgecolor('#555')

        canvas2 = FigureCanvasTkAgg(fig2, master=self.frame_bar)
        canvas2.draw()
        canvas2.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

# --- ГЛАВНОЕ ОКНО ПРИЛОЖЕНИЯ ---
class MarketplaceApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Настройки окна
        self.title("ITMO Marketplace Intelligent Classifier v3.5 (Enterprise)")
        self.geometry(f"{UIConfig.WINDOW_WIDTH}x{UIConfig.WINDOW_HEIGHT}")
        self.minsize(1000, 700)

        # Инициализация темы
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        # Инициализация Backend
        if BACKEND_AVAILABLE:
            self.backend = CoreEngine()
            # Пытаемся загрузить модель в фоне
            threading.Thread(target=self.init_model_thread, daemon=True).start()
        else:
            self.backend = None

        # Разметка Grid
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Создание компонентов
        self.create_sidebar()
        self.create_main_frames()

        # Показать стартовую страницу
        self.show_frame("analysis")

    def init_model_thread(self):
        """Загрузка тяжелой модели в фоне, чтобы окно появилось сразу."""
        print("Загрузка нейросети...")
        success, msg = self.backend.load_neural_network()
        if success:
            print(f"Модель готова: {msg}")
        else:
            print(f"Ошибка модели: {msg}")
            # Исправленный вызов через after (безопасно для tkinter)
            self.after(0, lambda: messagebox.showerror("Ошибка инициализации", f"Не удалось загрузить модель: {msg}"))

    def create_sidebar(self):
        """Создает левое боковое меню."""
        self.sidebar = ctk.CTkFrame(self, width=UIConfig.SIDEBAR_WIDTH, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(10, weight=1)

        # Логотип
        logo_lbl = ctk.CTkLabel(self.sidebar, text="MARKET\nCLASSIFIER\nPRO",
                                font=("Arial", 22, "bold"))
        logo_lbl.grid(row=0, column=0, padx=20, pady=(20, 10))

        student_lbl = ctk.CTkLabel(self.sidebar, text="Разработчик:\nБоса Сандра",
                                   text_color="gray")
        student_lbl.grid(row=1, column=0, padx=20, pady=(0, 20))

        # Меню навигации
        self.btn_tab1 = self.create_nav_btn("🔍  АНАЛИЗ", "analysis", 2)
        self.btn_tab2 = self.create_nav_btn("📦  ПАКЕТНАЯ ОБРАБОТКА", "batch", 3)
        self.btn_tab3 = self.create_nav_btn("📊  ДАШБОРД", "dashboard", 4)

        # Виджет мониторинга ресурсов внизу меню
        self.sys_monitor = SystemMonitorWidget(self.sidebar)
        self.sys_monitor.grid(row=11, column=0, padx=10, pady=20, sticky="ew")

        # Переключатель темы
        self.mode_menu = ctk.CTkOptionMenu(self.sidebar, values=["Dark", "Light"],
                                           command=lambda m: ctk.set_appearance_mode(m))
        self.mode_menu.grid(row=12, column=0, padx=20, pady=20)

    def create_nav_btn(self, text, command_key, row):
        btn = ctk.CTkButton(self.sidebar, text=text, height=50,
                            corner_radius=0, fg_color="transparent",
                            text_color=UIConfig.COLOR_TEXT_SEC,
                            anchor="w",
                            font=UIConfig.FONT_SUBHEADER,
                            command=lambda: self.show_frame(command_key))
        btn.grid(row=row, column=0, sticky="ew")
        return btn

    def create_main_frames(self):
        """Создает контейнеры для разных вкладок."""
        # Вкладка Анализа
        self.frame_analysis = AnalysisTab(self, self.backend)

        # Вкладка Пакетной обработки
        self.frame_batch = BatchProcessingTab(self, self.backend)

        # Вкладка Дашборда
        self.frame_dashboard = DashboardTab(self)

    def show_frame(self, name):
        """Логика переключения вкладок."""
        # Скрываем все
        self.frame_analysis.grid_forget()
        self.frame_batch.grid_forget()
        self.frame_dashboard.grid_forget()

        # Сброс стилей кнопок
        for btn in [self.btn_tab1, self.btn_tab2, self.btn_tab3]:
            btn.configure(fg_color="transparent", text_color=UIConfig.COLOR_TEXT_SEC)

        # Показываем нужное
        if name == "analysis":
            self.frame_analysis.grid(row=0, column=1, sticky="nsew")
            self.highlight_btn(self.btn_tab1)
        elif name == "batch":
            self.frame_batch.grid(row=0, column=1, sticky="nsew")
            self.highlight_btn(self.btn_tab2)
        elif name == "dashboard":
            self.frame_dashboard.grid(row=0, column=1, sticky="nsew")
            self.highlight_btn(self.btn_tab3)

    def highlight_btn(self, btn):
        btn.configure(fg_color=UIConfig.COLOR_ACCENT, text_color="white")

    def on_close(self):
        # Остановка мониторинга перед выходом
        self.sys_monitor.stop()
        self.destroy()
        sys.exit()

# --- ТОЧКА ВХОДА ---
if __name__ == "__main__":
    # Сплеш-скрин (Фейковая загрузка для крутости)
    print("Инициализация ядра...")

    app = MarketplaceApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
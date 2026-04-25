import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
from pathlib import Path
import shutil
import json
import argparse
import sys
DEFAULT_DATASET = Path('E:/Mindat_Dataset')
PROGRESS_FILE = '_verify_progress.json'

class VerifySession:

    def __init__(self, dataset_path: Path):
        self.dataset_path = dataset_path
        self.deleted_dir = dataset_path / '_deleted'
        self.skipped_dir = dataset_path / '_skipped'
        self.deleted_dir.mkdir(exist_ok=True)
        self.skipped_dir.mkdir(exist_ok=True)
        exts = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
        self.image_files = sorted([f for f in dataset_path.rglob('*') if f.suffix.lower() in exts and '_deleted' not in f.parts and ('_skipped' not in f.parts)])
        progress_path = dataset_path / PROGRESS_FILE
        if progress_path.exists():
            with open(progress_path, encoding='utf-8') as f:
                data = json.load(f)
            self.current_idx = data.get('current_idx', 0)
            self.stats = data.get('stats', {'kept': 0, 'deleted': 0, 'skipped': 0})
        else:
            self.current_idx = 0
            self.stats = {'kept': 0, 'deleted': 0, 'skipped': 0}
        self.current_idx = min(self.current_idx, len(self.image_files))

    def save_progress(self):
        progress_path = self.dataset_path / PROGRESS_FILE
        with open(progress_path, 'w', encoding='utf-8') as f:
            json.dump({'current_idx': self.current_idx, 'stats': self.stats}, f, indent=2)

    @property
    def current_image(self) -> Path | None:
        if 0 <= self.current_idx < len(self.image_files):
            return self.image_files[self.current_idx]
        return None

    def delete_current(self):
        img = self.current_image
        if img and img.exists():
            dst = self.deleted_dir / img.name
            if dst.exists():
                dst = self.deleted_dir / f'{img.stem}_{self.current_idx}{img.suffix}'
            shutil.move(str(img), str(dst))
            self.stats['deleted'] += 1
        self.current_idx += 1
        self.save_progress()

    def skip_current(self):
        img = self.current_image
        if img and img.exists():
            dst = self.skipped_dir / img.name
            if dst.exists():
                dst = self.skipped_dir / f'{img.stem}_{self.current_idx}{img.suffix}'
            shutil.copy2(str(img), str(dst))
        self.stats['skipped'] += 1
        self.current_idx += 1
        self.save_progress()

    def keep_current(self):
        self.stats['kept'] += 1
        self.current_idx += 1
        self.save_progress()

    def go_back(self):
        if self.current_idx > 0:
            self.current_idx -= 1
            self.save_progress()

class VerifierApp:
    CANVAS_SIZE = 580

    def __init__(self, root: tk.Tk, session: VerifySession):
        self.root = root
        self.session = session
        self.photo = None
        self._build_ui()
        self._show_current()
        root.bind('<k>', lambda e: self._keep())
        root.bind('<K>', lambda e: self._keep())
        root.bind('<d>', lambda e: self._delete())
        root.bind('<D>', lambda e: self._delete())
        root.bind('<s>', lambda e: self._skip())
        root.bind('<S>', lambda e: self._skip())
        root.bind('<Left>', lambda e: self._back())
        root.bind('<Right>', lambda e: self._keep())
        root.bind('<Escape>', lambda e: self._quit())

    def _build_ui(self):
        self.root.title('Mineral Image Verifier')
        self.root.configure(bg='#1a1a2e')
        self.root.resizable(False, False)
        tk.Label(self.root, text='🔬 Mineral Image Verifier', font=('Helvetica', 16, 'bold'), bg='#1a1a2e', fg='#e0e0ff').pack(pady=(10, 0))
        canvas_frame = tk.Frame(self.root, bg='#0f3460', bd=2, relief='groove')
        canvas_frame.pack(padx=15, pady=10)
        self.canvas = tk.Canvas(canvas_frame, width=self.CANVAS_SIZE, height=self.CANVAS_SIZE, bg='#0d0d1a', highlightthickness=0)
        self.canvas.pack()
        self.info_var = tk.StringVar(value='Loading...')
        tk.Label(self.root, textvariable=self.info_var, font=('Courier', 10), bg='#1a1a2e', fg='#a0a0c0', wraplength=580, justify='center').pack(pady=(0, 5))
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(self.root, variable=self.progress_var, maximum=len(self.session.image_files), length=580, mode='determinate')
        self.progress_bar.pack(padx=15, pady=(0, 5))
        self.stats_var = tk.StringVar(value='')
        tk.Label(self.root, textvariable=self.stats_var, font=('Helvetica', 10), bg='#1a1a2e', fg='#80a0c0').pack()
        btn_frame = tk.Frame(self.root, bg='#1a1a2e')
        btn_frame.pack(pady=10)
        btn_style = {'width': 14, 'height': 2, 'font': ('Helvetica', 11, 'bold'), 'bd': 0, 'relief': 'flat'}
        tk.Button(btn_frame, text='← Back', command=self._back, bg='#555577', fg='white', **btn_style).grid(row=0, column=0, padx=5)
        tk.Button(btn_frame, text='✅ Keep  [K]', command=self._keep, bg='#1a7a3a', fg='white', **btn_style).grid(row=0, column=1, padx=5)
        tk.Button(btn_frame, text='⏭ Skip  [S]', command=self._skip, bg='#7a5a1a', fg='white', **btn_style).grid(row=0, column=2, padx=5)
        tk.Button(btn_frame, text='❌ Delete [D]', command=self._delete, bg='#7a1a1a', fg='white', **btn_style).grid(row=0, column=3, padx=5)
        tk.Label(self.root, text='Shortcuts: K=Keep  D=Delete  S=Skip  ←→=Navigate  Esc=Quit', font=('Helvetica', 9), bg='#1a1a2e', fg='#606080').pack(pady=(0, 10))

    def _show_current(self):
        img_path = self.session.current_image
        total = len(self.session.image_files)
        if img_path is None or self.session.current_idx >= total:
            self.canvas.delete('all')
            self.canvas.create_text(self.CANVAS_SIZE // 2, self.CANVAS_SIZE // 2, text='🎉 Verification Complete!', fill='#80ff80', font=('Helvetica', 20, 'bold'))
            self.info_var.set(f"All {total} images reviewed.\nKept: {self.session.stats['kept']}  |  Deleted: {self.session.stats['deleted']}  |  Skipped: {self.session.stats['skipped']}")
            return
        try:
            img = Image.open(img_path)
            img.thumbnail((self.CANVAS_SIZE, self.CANVAS_SIZE), Image.LANCZOS)
            self.photo = ImageTk.PhotoImage(img)
            self.canvas.delete('all')
            x = self.CANVAS_SIZE // 2
            y = self.CANVAS_SIZE // 2
            self.canvas.create_image(x, y, image=self.photo, anchor='center')
        except Exception as e:
            self.canvas.delete('all')
            self.canvas.create_text(self.CANVAS_SIZE // 2, self.CANVAS_SIZE // 2, text=f'Could not load image\n{e}', fill='red', font=('Helvetica', 12))
        class_name = img_path.parent.name
        idx = self.session.current_idx + 1
        self.info_var.set(f'Class: {class_name}  |  Image {idx}/{total}\n{img_path.name}')
        self.progress_var.set(self.session.current_idx)
        s = self.session.stats
        self.stats_var.set(f"Kept: {s['kept']}   Deleted: {s['deleted']}   Skipped: {s['skipped']}")

    def _keep(self):
        self.session.keep_current()
        self._show_current()

    def _delete(self):
        self.session.delete_current()
        self._show_current()

    def _skip(self):
        self.session.skip_current()
        self._show_current()

    def _back(self):
        self.session.go_back()
        self._show_current()

    def _quit(self):
        self.session.save_progress()
        s = self.session.stats
        idx = self.session.current_idx
        total = len(self.session.image_files)
        messagebox.showinfo('Session Saved', f"Progress saved at image {idx}/{total}\nKept: {s['kept']}  Deleted: {s['deleted']}  Skipped: {s['skipped']}\n\nRe-run this script to resume.")
        self.root.quit()

def main():
    parser = argparse.ArgumentParser(description='Manual mineral image verifier')
    parser.add_argument('--path', type=str, default=str(DEFAULT_DATASET), help=f'Dataset root path (default: {DEFAULT_DATASET})')
    parser.add_argument('--class', dest='mineral_class', type=str, default=None, help='Verify a single class folder only')
    args = parser.parse_args()
    dataset_path = Path(args.path)
    if args.mineral_class:
        dataset_path = dataset_path / args.mineral_class
    if not dataset_path.exists():
        print(f'[ERROR] Path does not exist: {dataset_path}')
        sys.exit(1)
    session = VerifySession(dataset_path)
    total = len(session.image_files)
    if total == 0:
        print(f'[INFO] No images found in: {dataset_path}')
        print('       Run data_pipeline/scrape_mindat.py first.')
        sys.exit(0)
    remaining = total - session.current_idx
    print(f'Found {total} images. Resuming from #{session.current_idx + 1} ({remaining} remaining).')
    root = tk.Tk()
    root.protocol('WM_DELETE_WINDOW', lambda: None)
    app = VerifierApp(root, session)
    root.mainloop()
if __name__ == '__main__':
    main()
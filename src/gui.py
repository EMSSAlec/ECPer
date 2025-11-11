import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import fitz
import os
from src.pdf_processor import PDFProcessor
from typing import Optional
import threading

class PDFComparerGUI:
    def __init__(self):
        self.root = ctk.CTk()
        self.root.title("PDF Comparer")
        self.root.geometry("1200x800")
        
        # Theme setup
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        self.old_pdf_path: Optional[str] = None
        self.new_pdf_path: Optional[str] = None
        self.output_folder: Optional[str] = None
        
        self._create_widgets()
        self._setup_layout()
    
    def _create_widgets(self):
        # File selection frame
        self.file_frame = ctk.CTkFrame(self.root)
        
        # Old PDF selection
        self.old_pdf_btn = ctk.CTkButton(
            self.file_frame, 
            text="Select Old PDF",
            command=self._select_old_pdf
        )
        self.old_pdf_label = ctk.CTkLabel(
            self.file_frame,
            text="No file selected",
            wraplength=400
        )
        
        # New PDF selection
        self.new_pdf_btn = ctk.CTkButton(
            self.file_frame,
            text="Select New PDF",
            command=self._select_new_pdf
        )
        self.new_pdf_label = ctk.CTkLabel(
            self.file_frame,
            text="No file selected",
            wraplength=400
        )
        
        # Output folder selection
        self.output_folder_btn = ctk.CTkButton(
            self.file_frame,
            text="Select Output Folder",
            command=self._select_output_folder
        )
        self.output_folder_label = ctk.CTkLabel(
            self.file_frame,
            text="No folder selected",
            wraplength=400
        )
        
        # Compare button
        self.compare_btn = ctk.CTkButton(
            self.file_frame,
            text="Compare PDFs",
            command=self._compare_pdfs,
            state="disabled"
        )
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(
            self.file_frame,
            variable=self.progress_var,
            maximum=100
        )
        
        # Status label
        self.status_label = ctk.CTkLabel(
            self.file_frame,
            text="",
            wraplength=400
        )
        
        # Preview frame
        self.preview_frame = ctk.CTkFrame(self.root)
        
        # Old PDF preview
        self.old_preview_label = ctk.CTkLabel(
            self.preview_frame,
            text="Old PDF Preview"
        )
        self.old_preview_canvas = tk.Canvas(
            self.preview_frame,
            bg='white',
            width=400,
            height=500
        )
        
        # New PDF preview
        self.new_preview_label = ctk.CTkLabel(
            self.preview_frame,
            text="New PDF Preview"
        )
        self.new_preview_canvas = tk.Canvas(
            self.preview_frame,
            bg='white',
            width=400,
            height=500
        )
        
        # Page navigation
        self.page_frame = ctk.CTkFrame(self.preview_frame)
        self.prev_page_btn = ctk.CTkButton(
            self.page_frame,
            text="Previous Page",
            command=self._prev_page,
            state="disabled"
        )
        self.page_label = ctk.CTkLabel(
            self.page_frame,
            text="Page: 0/0"
        )
        self.next_page_btn = ctk.CTkButton(
            self.page_frame,
            text="Next Page",
            command=self._next_page,
            state="disabled"
        )
    
    def _setup_layout(self):
        # File frame layout
        self.file_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        
        self.old_pdf_btn.pack(pady=5)
        self.old_pdf_label.pack(pady=5)
        
        self.new_pdf_btn.pack(pady=5)
        self.new_pdf_label.pack(pady=5)
        
        self.output_folder_btn.pack(pady=5)
        self.output_folder_label.pack(pady=5)
        
        self.compare_btn.pack(pady=20)
        self.progress_bar.pack(fill=tk.X, pady=5)
        self.status_label.pack(pady=5)
        
        # Preview frame layout
        self.preview_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.old_preview_label.pack(pady=5)
        self.old_preview_canvas.pack(pady=5)
        
        self.new_preview_label.pack(pady=5)
        self.new_preview_canvas.pack(pady=5)
        
        # Page navigation layout
        self.page_frame.pack(fill=tk.X, pady=10)
        self.prev_page_btn.pack(side=tk.LEFT, padx=5)
        self.page_label.pack(side=tk.LEFT, padx=5)
        self.next_page_btn.pack(side=tk.LEFT, padx=5)
    
    def _select_old_pdf(self):
        path = filedialog.askopenfilename(
            filetypes=[("PDF files", "*.pdf")]
        )
        if path:
            self.old_pdf_path = path
            self.old_pdf_label.configure(text=os.path.basename(path))
            self._load_preview(path, is_old=True)
            self._check_compare_button()
    
    def _select_new_pdf(self):
        path = filedialog.askopenfilename(
            filetypes=[("PDF files", "*.pdf")]
        )
        if path:
            self.new_pdf_path = path
            self.new_pdf_label.configure(text=os.path.basename(path))
            self._load_preview(path, is_old=False)
            self._check_compare_button()
    
    def _select_output_folder(self):
        path = filedialog.askdirectory()
        if path:
            self.output_folder = path
            self.output_folder_label.configure(text=path)
            self._check_compare_button()
    
    def _check_compare_button(self):
        if all([self.old_pdf_path, self.new_pdf_path, self.output_folder]):
            self.compare_btn.configure(state="normal")
        else:
            self.compare_btn.configure(state="disabled")
    
    def _compare_pdfs(self):
        self.compare_btn.configure(state="disabled")
        self.status_label.configure(text="Comparing PDFs...")
        self.progress_var.set(0)
        
        # Start comparison in a separate thread
        thread = threading.Thread(target=self._run_comparison)
        thread.start()
    
    def _run_comparison(self):
        try:
            processor = PDFProcessor(self.old_pdf_path, self.new_pdf_path)
            
            # Extract text blocks
            self.progress_var.set(20)
            self.status_label.configure(text="Extracting text from PDFs...")
            old_blocks = processor.extract_text_blocks(processor.old_doc)
            new_blocks = processor.extract_text_blocks(processor.new_doc)
            
            # Compare text blocks
            self.progress_var.set(40)
            self.status_label.configure(text="Comparing text blocks...")
            changes = processor.compare_text_blocks(old_blocks, new_blocks)
            
            # Compare images
            self.progress_var.set(60)
            self.status_label.configure(text="Comparing images...")
            image_changes = processor.compare_images()
            
            # Create output PDF
            self.progress_var.set(80)
            self.status_label.configure(text="Creating comparison PDF...")
            output_path = os.path.join(
                self.output_folder,
                "comparison_result.pdf"
            )
            processor.create_comparison_pdf(output_path, changes, image_changes)
            
            self.progress_var.set(100)
            self.status_label.configure(
                text=f"Comparison complete!\nOutput saved to: {output_path}"
            )
            
        except Exception as e:
            self.status_label.configure(
                text=f"Error during comparison: {str(e)}"
            )
        finally:
            self.compare_btn.configure(state="normal")
    
    def _load_preview(self, pdf_path: str, is_old: bool):
        try:
            doc = fitz.open(pdf_path)
            if len(doc) > 0:
                self.current_page = 0
                self._update_preview(doc, is_old)
                self._update_navigation_buttons(doc)
        except Exception as e:
            if is_old:
                self.old_preview_label.configure(
                    text=f"Error loading preview: {str(e)}"
                )
            else:
                self.new_preview_label.configure(
                    text=f"Error loading preview: {str(e)}"
                )
    
    def _update_preview(self, doc, is_old: bool):
        canvas = self.old_preview_canvas if is_old else self.new_preview_canvas
        page = doc[self.current_page]
        
        # Convert PDF page to image
        pix = page.get_pixmap(matrix=fitz.Matrix(0.5, 0.5))
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        
        # Convert to PhotoImage and keep a reference
        photo = ImageTk.PhotoImage(img)
        if is_old:
            self.old_preview_image = photo
        else:
            self.new_preview_image = photo
        
        # Update canvas
        canvas.delete("all")
        canvas.create_image(0, 0, anchor=tk.NW, image=photo)
    
    def _update_navigation_buttons(self, doc):
        total_pages = len(doc)
        self.page_label.configure(text=f"Page: {self.current_page + 1}/{total_pages}")
        
        self.prev_page_btn.configure(
            state="normal" if self.current_page > 0 else "disabled"
        )
        self.next_page_btn.configure(
            state="normal" if self.current_page < total_pages - 1 else "disabled"
        )
    
    def _prev_page(self):
        if self.current_page > 0:
            self.current_page -= 1
            if self.old_pdf_path:
                self._load_preview(self.old_pdf_path, is_old=True)
            if self.new_pdf_path:
                self._load_preview(self.new_pdf_path, is_old=False)
    
    def _next_page(self):
        if self.old_pdf_path:
            doc = fitz.open(self.old_pdf_path)
            if self.current_page < len(doc) - 1:
                self.current_page += 1
                self._load_preview(self.old_pdf_path, is_old=True)
                if self.new_pdf_path:
                    self._load_preview(self.new_pdf_path, is_old=False)
    
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    app = PDFComparerGUI()
    app.run()
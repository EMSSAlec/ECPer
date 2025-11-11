import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import fitz  # PyMuPDF
import io, os, cv2, numpy as np
import difflib, json, time, traceback
import unicodedata, re, math, itertools
from collections import Counter
try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False
import json
from PIL import Image, ImageTk
try:
    from skimage.metrics import structural_similarity as ssim
    HAS_SSIM = True
except Exception:
    HAS_SSIM = False
try:
    import pytesseract
    HAS_TESSERACT = True
except Exception:
    HAS_TESSERACT = False

class PDFComparerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PDF Comparison Tool")
        self.from_pdf = None
        self.to_pdf = None
        self.save_dir = None
        self.confidence_threshold = 0.15
        self.debug_mode = True
        self.create_widgets()

    def write_debug_info(self, stage: str, data: dict):
        if not self.debug_mode:
            return

        # Get the directory where the script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        debug_dir = os.path.join(script_dir, 'debug_output')
        os.makedirs(debug_dir, exist_ok=True)

        filename = f"{stage}.json"
        filepath = os.path.join(debug_dir, filename)

        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                print(f"Debug info saved: {filename}")
        except Exception as e:
            # If logging fails we still want to surface to console
            print(f"Error (DEBUG_WRITE): {e}")

    def log_error(self, error_type: str, details: str):
        """Log errors to a text file in the project directory."""
        # Always print errors to console
        print(f"Error ({error_type}): {details}")
            
        # Get the directory where the script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        debug_dir = os.path.join(script_dir, 'debug_output')
        os.makedirs(debug_dir, exist_ok=True)
        
        log_path = os.path.join(debug_dir, 'error_log.txt')
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        
        try:
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(f"[{timestamp}] {error_type}: {details}\n")
        except Exception as e:
            print(f"Error logging failed: {e}")
        

    def load_to_pdf(self):
        path = filedialog.askopenfilename(filetypes=[("PDF files", "*.pdf")])
        if path:
            try:
                # Validate PDF
                doc = fitz.open(path)
                if len(doc) == 0:
                    raise ValueError("PDF has no pages")
                doc.close()
                
                self.to_pdf = path
                self.preview_pdf(path, self.right_canvas)
                
            except Exception as e:
                self.log_error('PDF_LOAD', f"Failed to load TO PDF: {str(e)}")
                messagebox.showerror("Error", f"Failed to load PDF: {str(e)}")

    def preview_pdf(self, path, label):
        try:
            doc = fitz.open(path)
            page = doc.load_page(0)
            pix = page.get_pixmap(matrix=fitz.Matrix(0.4, 0.4))
            img = Image.open(io.BytesIO(pix.tobytes("ppm")))
            img_tk = ImageTk.PhotoImage(img)
            label.configure(image=img_tk)
            label.image = img_tk
            doc.close()
        except Exception as e:
            self.log_error('PREVIEW', f"Failed to preview PDF: {str(e)}")
            messagebox.showerror("Error", f"Failed to preview PDF: {str(e)}")

    def generate_visual_diff(self):
        if not (self.from_pdf and self.to_pdf):
            messagebox.showerror("Error", "Select both PDFs first")
            return
            
        print("\nStarting comparison...")
        
        try:
            # Open and validate PDFs
            def validate_pdf(path, label):
                try:
                    doc = fitz.open(path)
                    page_count = len(doc)
                    self.write_debug_info(f'{label}_pdf_info', {
                        'path': path,
                        'page_count': page_count,
                        'metadata': doc.metadata
                    })
                    return doc
                except Exception as e:
                    self.log_error('PDF_OPEN', f"Failed to open {label} PDF {path}: {str(e)}")
                    raise
            
            from_doc = validate_pdf(self.from_pdf, 'from')
            to_doc = validate_pdf(self.to_pdf, 'to')

            # Extract text and create blocks for both documents
            def extract_text_blocks(doc, label):
                # Improved extraction: use dict output to capture blocks/lines/spans
                pages = []
                debug_data = {'pages': []}

                for i in range(len(doc)):
                    try:
                        page_debug = {'page_number': i + 1}
                        page = doc[i]

                        # Full page text (for debugging and diffing)
                        full_text = page.get_text("text")
                        page_debug['full_text_sample'] = full_text[:2000]
                        page_debug['full_text_len'] = len(full_text)

                        # Use structured extraction to get spans (better for tables and layouts)
                        d = page.get_text("dict")
                        spans = []
                        word_count = 0

                        for block in d.get('blocks', []):
                            # Only consider text blocks (type 0)
                            if block.get('type', 0) != 0:
                                continue
                            for line in block.get('lines', []):
                                # compute a line y-mid for grouping
                                for span in line.get('spans', []):
                                    text = span.get('text', '').strip()
                                    if not text:
                                        continue
                                    bbox = span.get('bbox', None)
                                    if bbox and len(bbox) >= 4:
                                        x0, y0, x1, y1 = bbox[0], bbox[1], bbox[2], bbox[3]
                                    else:
                                        # fallback to font size/origin if bbox not present
                                        origin = span.get('origin', [0, 0])
                                        x0 = origin[0]
                                        y0 = origin[1]
                                        x1 = x0 + span.get('size', 0) * len(text)
                                        y1 = y0 + span.get('size', 0)

                                    spans.append({
                                        'x0': float(x0), 'y0': float(y0),
                                        'x1': float(x1), 'y1': float(y1),
                                        'text': text
                                    })
                                    word_count += len(text.split())

                        page_debug.update({
                            'word_count': word_count,
                            'span_count': len(spans),
                            'sample_spans': spans[:6]
                        })

                        pages.append(spans)
                        debug_data['pages'].append(page_debug)

                    except Exception as e:
                        error_msg = f"Error processing page {i+1}: {str(e)}"
                        self.log_error('TEXT_EXTRACTION', error_msg)
                        pages.append([])
                        debug_data['pages'].append({
                            'page_number': i + 1,
                            'error': error_msg
                        })

                self.write_debug_info(f'{label}_text_blocks', debug_data)
                return pages

            from_blocks = extract_text_blocks(from_doc, 'from')
            to_blocks = extract_text_blocks(to_doc, 'to')

            # Detect common headers/footers
            ignore_texts = self.detect_headers_footers(
                from_blocks if len(from_blocks) >= len(to_blocks) else to_blocks,
                from_doc if len(from_blocks) >= len(to_blocks) else to_doc
            )
            
            self.write_debug_info('detected_headers_footers', {
                'ignore_texts': list(ignore_texts)
            })

            # Create output copies
            annotated_from = fitz.open(self.from_pdf)
            annotated_to = fitz.open(self.to_pdf)

            # Compare and annotate
            comparison_results = {'pages': []}

            num_pages = min(len(from_doc), len(to_doc))
            print(f"\nComparing {num_pages} pages...")
            
            for i in range(num_pages):
                page_debug = {
                    'page_number': i + 1,
                    'changes': []
                }
                
                try:
                    print(f"\nAnalyzing page {i+1} of {num_pages}...")
                    from_words = from_blocks[i]
                    to_words = to_blocks[i]
                    
                    # Filter out headers/footers
                    from_words = [w for w in from_words 
                                if self.normalize_text(w['text']) not in ignore_texts]
                    to_words = [w for w in to_words 
                              if self.normalize_text(w['text']) not in ignore_texts]
                    
                    # Group words into blocks
                    from_blocks = self.group_words_into_blocks(from_words)
                    to_blocks = self.group_words_into_blocks(to_words)
                    
                    # Convert blocks to merged boxes
                    from_merged = [self.merge_word_boxes(block) for block in from_blocks]
                    to_merged = [self.merge_word_boxes(block) for block in to_blocks]
                    
                    from_changes = []
                    to_changes = []
                    
                    print(f"  From blocks: {len(from_blocks)}")
                    print(f"  To blocks: {len(to_blocks)}")
                    
                    # First compare FROM -> TO blocks
                    for fb in from_merged:
                        if not fb:
                            continue
                            
                        best_match = None
                        best_score = 0
                        from_text = self.normalize_text(fb['text'])
                        
                        # Debug first block comparison
                        if len(from_changes) == 0:
                            print(f"  Sample FROM block: '{from_text}'")
                        
                        # Try to find match in TO document
                        for tb in to_merged:
                            if not tb:
                                continue
                            to_text = self.normalize_text(tb['text'])
                            
                            # Text similarity (more weight)
                            text_score = difflib.SequenceMatcher(None, from_text, to_text).ratio()
                            
                            # Position similarity (less weight)
                            y_diff = abs((fb['y0'] + fb['y1'])/2 - (tb['y0'] + tb['y1'])/2)
                            x_diff = abs((fb['x0'] + fb['x1'])/2 - (tb['x0'] + tb['x1'])/2)
                            pos_score = 1.0 - min(1.0, (y_diff + x_diff) / 100.0)
                            
                            # Combined score (80% text, 20% position)
                            score = text_score * 0.8 + pos_score * 0.2
                            
                            if score > best_score:
                                best_score = score
                                best_match = tb
                        
                        if best_score < 0.85:  # Threshold for considering as different
                            from_changes.append({
                                'text': fb['text'],
                                'bbox': [fb['x0'], fb['y0'], fb['x1'], fb['y1']],
                                'best_match_score': best_score,
                                'best_match': best_match['text'] if best_match else None
                            })
                            try:
                                # Add annotation to FROM PDF
                                page = annotated_from[i]
                                rect = fitz.Rect(fb['x0'], fb['y0'], fb['x1'], fb['y1'])
                                # Ensure valid coordinates
                                if rect.is_valid and rect.get_area() > 0:
                                    annot = page.add_rect_annot(rect)
                                    if annot:
                                        annot.set_colors(stroke=(0.2, 0.2, 1), fill=(0.8, 0.9, 1))
                                        annot.set_opacity(0.25)
                                        annot.update()
                            except Exception as e:
                                self.log_error('ANNOTATION', 
                                    f"Failed to add FROM annotation on page {i+1}: {str(e)}")
                    
                    # Now compare TO -> FROM blocks
                    for tb in to_merged:
                        if not tb:
                            continue
                            
                        best_match = None
                        best_score = 0
                        to_text = self.normalize_text(tb['text'])
                        
                        # Try to find match in FROM document
                        for fb in from_merged:
                            if not fb:
                                continue
                            from_text = self.normalize_text(fb['text'])
                            
                            # Text similarity (more weight)
                            text_score = difflib.SequenceMatcher(None, from_text, to_text).ratio()
                            
                            # Position similarity (less weight)
                            y_diff = abs((fb['y0'] + fb['y1'])/2 - (tb['y0'] + tb['y1'])/2)
                            x_diff = abs((fb['x0'] + fb['x1'])/2 - (tb['x0'] + tb['x1'])/2)
                            pos_score = 1.0 - min(1.0, (y_diff + x_diff) / 100.0)
                            
                            # Combined score (80% text, 20% position)
                            score = text_score * 0.8 + pos_score * 0.2
                            
                            if score > best_score:
                                best_score = score
                                best_match = tb
                        
                        # Lower threshold for blocks since we're checking position too
                        if best_score < 0.85:  # More lenient threshold
                            to_changes.append({
                                'text': tb['text'],
                                'bbox': [tb['x0'], tb['y0'], tb['x1'], tb['y1']],
                                'best_match_score': best_score,
                                'best_match': best_match['text'] if best_match else None
                            })
                            try:
                                # Add annotation to TO PDF
                                page = annotated_to[i]
                                rect = fitz.Rect(tb['x0'], tb['y0'], tb['x1'], tb['y1'])
                                # Ensure valid coordinates
                                if rect.is_valid and rect.get_area() > 0:
                                    annot = page.add_rect_annot(rect)
                                    if annot:
                                        annot.set_colors(stroke=(1, 0.2, 0.2), fill=(1, 0.85, 0.85))
                                        annot.set_opacity(0.25)
                                        annot.update()
                            except Exception as e:
                                self.log_error('ANNOTATION', 
                                    f"Failed to add TO annotation on page {i+1}: {str(e)}")
                    
                    # Update debug info
                    page_debug['changes'] = {
                        'from_document': from_changes,
                        'to_document': to_changes
                    }
                    
                except Exception as e:
                    error_msg = f"Error comparing page {i+1}: {str(e)}"
                    self.log_error('COMPARISON', error_msg)
                    page_debug['error'] = error_msg
                
                comparison_results['pages'].append(page_debug)
            
            # Save debug output
            self.write_debug_info('comparison_results', comparison_results)
            
            try:
                # Save annotated PDFs
                if self.save_dir:
                    print("\nSaving annotated PDFs...")
                    from_path = os.path.join(self.save_dir, 'FROM_annotated.pdf')
                    to_path = os.path.join(self.save_dir, 'TO_annotated.pdf')
                    # Refresh document objects to ensure all changes are saved
                    annotated_from.saveIncr()  # Save incremental changes
                    annotated_to.saveIncr()    # Save incremental changes
                    # Now save to new files
                    annotated_from.save(from_path, garbage=4, deflate=True, clean=True)
                    annotated_to.save(to_path, garbage=4, deflate=True, clean=True)
                    print(f"Saved annotated PDFs to:\n{from_path}\n{to_path}")
                else:
                    print("\nNo save directory selected - skipping PDF output")
            except Exception as e:
                self.log_error('SAVE_PDF', f"Failed to save annotated PDFs: {str(e)}")
            finally:
                # Always clean up
                from_doc.close()
                to_doc.close()
                annotated_from.close()
                annotated_to.close()
            
            messagebox.showinfo("Success", 
                              "Comparison complete. Check debug_output folder for details.")
            
        except Exception as e:
            error_msg = f"Comparison failed: {str(e)}\n{traceback.format_exc()}"
            self.log_error('FATAL', error_msg)
            messagebox.showerror("Error", f"Comparison failed: {str(e)}\n"
                               "Check debug_output/error_log.txt for details.")

    def test_text_recognition(self):
        """Extract text from both PDFs and show a unified diff for the first differing page."""
        if not (self.from_pdf and self.to_pdf):
            messagebox.showerror("Error", "Select both PDFs first.")
            return

        try:
            from_doc = fitz.open(self.from_pdf)
            to_doc = fitz.open(self.to_pdf)

            # Create debug output
            debug_data = {'pages': []}

            win = tk.Toplevel(self.root)
            win.title("Text Recognition Results")
            txt = tk.Text(win, wrap='none')
            txt.pack(fill='both', expand=True)

            max_pages = min(len(from_doc), len(to_doc))
            for i in range(max_pages):
                page_debug = {'page_number': i + 1}
                
                try:
                    print(f"\nProcessing page {i+1}...")
                    text1 = from_doc[i].get_text("text")
                    text2 = to_doc[i].get_text("text")
                    
                    # Store raw text samples
                    page_debug.update({
                        'from_sample': text1[:200],
                        'to_sample': text2[:200]
                    })
                    
                    # Normalize both texts
                    norm1 = self.normalize_text(text1)
                    norm2 = self.normalize_text(text2)
                    
                    page_debug.update({
                        'from_normalized': norm1[:200],
                        'to_normalized': norm2[:200],
                        'different': norm1 != norm2
                    })

                    if norm1 != norm2:
                        # Create unified diff
                        diff = difflib.unified_diff(
                            text1.splitlines(keepends=True),
                            text2.splitlines(keepends=True),
                            fromfile=f'FROM page {i+1}',
                            tofile=f'TO page {i+1}'
                        )
                        diff_text = ''.join(list(diff))
                        
                        txt.insert('end', f"\n{'='*40}\n")
                        txt.insert('end', f"Differences on page {i+1}:\n")
                        txt.insert('end', diff_text)
                        
                        page_debug['diff'] = diff_text
                        
                except Exception as e:
                    error_msg = f"Error processing page {i+1}: {str(e)}"
                    self.log_error('TEXT_RECOGNITION', error_msg)
                    page_debug['error'] = error_msg

                debug_data['pages'].append(page_debug)

            if self.debug_mode:
                self.write_debug_info('text_recognition_test', debug_data)

            from_doc.close()
            to_doc.close()

        except Exception as e:
            error_msg = f"Text recognition test failed: {str(e)}\n{traceback.format_exc()}"
            self.log_error('TEXT_TEST', error_msg)
            messagebox.showerror("Error", 
                               "Text recognition test failed. Check debug output for details.")


if __name__ == "__main__":
    root = tk.Tk()
    app = PDFComparerApp(root)
    root.mainloop()
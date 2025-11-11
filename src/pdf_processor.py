import fitz  # pymupdf
import pymupdf4llm
import cv2
import numpy as np
from PIL import Image
import json
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict

@dataclass
class TextBlock:
    text: str
    bbox: Tuple[float, float, float, float]
    page_num: int

@dataclass
class Change:
    old_text: str
    new_text: str
    old_bbox: Optional[Tuple[float, float, float, float]]
    new_bbox: Optional[Tuple[float, float, float, float]]
    page_num: int
    change_type: str  # 'addition', 'deletion', 'modification'

class PDFProcessor:
    def __init__(self, old_pdf_path: str, new_pdf_path: str):
        self.old_doc = fitz.open(old_pdf_path)
        self.new_doc = fitz.open(new_pdf_path)
        self.debug_dir = "debug_output"
        os.makedirs(self.debug_dir, exist_ok=True)
        os.makedirs(os.path.join(self.debug_dir, "region_images"), exist_ok=True)

    def extract_text_blocks(self, doc: fitz.Document) -> List[TextBlock]:
        """Extract text blocks from the document with their positions."""
        blocks = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            # Get blocks using pymupdf's native method first
            page_blocks = page.get_text("dict")["blocks"]
            for block in page_blocks:
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            if span.get("text", "").strip():
                                blocks.append(TextBlock(
                                    text=span["text"],
                                    bbox=span["bbox"],
                                    page_num=page_num
                                ))
        return blocks

    def compare_text_blocks(self, old_blocks: List[TextBlock], new_blocks: List[TextBlock]) -> List[Change]:
        """Compare text blocks and identify changes."""
        changes = []
        old_by_page = self._group_blocks_by_page(old_blocks)
        new_by_page = self._group_blocks_by_page(new_blocks)
        
        max_pages = max(len(old_by_page), len(new_by_page))
        
        for page_num in range(max_pages):
            old_page_blocks = old_by_page.get(page_num, [])
            new_page_blocks = new_by_page.get(page_num, [])
            
            # Find modifications and deletions
            for old_block in old_page_blocks:
                match_found = False
                for new_block in new_page_blocks:
                    if self._blocks_are_similar(old_block, new_block):
                        if old_block.text != new_block.text:
                            changes.append(Change(
                                old_text=old_block.text,
                                new_text=new_block.text,
                                old_bbox=old_block.bbox,
                                new_bbox=new_block.bbox,
                                page_num=page_num,
                                change_type='modification'
                            ))
                        match_found = True
                        break
                
                if not match_found:
                    changes.append(Change(
                        old_text=old_block.text,
                        new_text="",
                        old_bbox=old_block.bbox,
                        new_bbox=None,
                        page_num=page_num,
                        change_type='deletion'
                    ))
            
            # Find additions
            for new_block in new_page_blocks:
                if not any(self._blocks_are_similar(old_block, new_block) 
                         for old_block in old_page_blocks):
                    changes.append(Change(
                        old_text="",
                        new_text=new_block.text,
                        old_bbox=None,
                        new_bbox=new_block.bbox,
                        page_num=page_num,
                        change_type='addition'
                    ))
        
        return changes

    def _group_blocks_by_page(self, blocks: List[TextBlock]) -> Dict[int, List[TextBlock]]:
        """Group text blocks by page number."""
        grouped = {}
        for block in blocks:
            if block.page_num not in grouped:
                grouped[block.page_num] = []
            grouped[block.page_num].append(block)
        return grouped

    def _blocks_are_similar(self, block1: TextBlock, block2: TextBlock) -> bool:
        """Check if two blocks are similar based on position and content."""
        # Consider blocks similar if they overlap significantly
        b1 = block1.bbox
        b2 = block2.bbox
        
        # Calculate intersection area
        x_left = max(b1[0], b2[0])
        y_top = max(b1[1], b2[1])
        x_right = min(b1[2], b2[2])
        y_bottom = min(b1[3], b2[3])
        
        if x_right < x_left or y_bottom < y_top:
            return False
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        
        # If either area is 0, avoid division by zero
        if area1 == 0 or area2 == 0:
            return False
        
        overlap_ratio = intersection / min(area1, area2)
        return overlap_ratio > 0.5

    def compare_images(self) -> List[dict]:
        """Compare images in both PDFs and detect visual differences."""
        image_changes = []
        
        max_pages = max(len(self.old_doc), len(self.new_doc))
        
        for page_num in range(max_pages):
            if page_num < len(self.old_doc) and page_num < len(self.new_doc):
                # Convert PDF pages to images
                old_pix = self.old_doc[page_num].get_pixmap()
                new_pix = self.new_doc[page_num].get_pixmap()
                
                # Convert to numpy arrays
                old_img = np.frombuffer(old_pix.samples, dtype=np.uint8).reshape(
                    old_pix.height, old_pix.width, 3)
                new_img = np.frombuffer(new_pix.samples, dtype=np.uint8).reshape(
                    new_pix.height, new_pix.width, 3)
                
                # Resize images to same dimensions if different
                if old_img.shape != new_img.shape:
                    new_img = cv2.resize(new_img, (old_img.shape[1], old_img.shape[0]))
                
                # Convert to grayscale
                old_gray = cv2.cvtColor(old_img, cv2.COLOR_RGB2GRAY)
                new_gray = cv2.cvtColor(new_img, cv2.COLOR_RGB2GRAY)
                
                # Calculate absolute difference
                diff = cv2.absdiff(old_gray, new_gray)
                
                # Threshold the difference image
                _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
                
                # Find contours of differences
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                # Filter out small differences (noise)
                significant_contours = [cnt for cnt in contours 
                                     if cv2.contourArea(cnt) > 100]
                
                if significant_contours:
                    for i, contour in enumerate(significant_contours):
                        x, y, w, h = cv2.boundingRect(contour)
                        image_changes.append({
                            'page_num': page_num,
                            'bbox': (x, y, x + w, y + h),
                            'area': cv2.contourArea(contour)
                        })
                        
                        # Save debug image
                        debug_img = old_img.copy()
                        cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
                        debug_path = os.path.join(self.debug_dir, "region_images", 
                                               f"page_{page_num}_diff_{i}.png")
                        cv2.imwrite(debug_path, cv2.cvtColor(debug_img, cv2.COLOR_RGB2BGR))
        
        return image_changes

    def create_comparison_pdf(self, output_path: str, changes: List[Change], 
                            image_changes: List[dict]) -> None:
        """Create a new PDF with highlighted changes."""
        output_doc = fitz.open()
        
        max_pages = max(len(self.old_doc), len(self.new_doc))
        
        for page_num in range(max_pages):
            # Add old document page
            if page_num < len(self.old_doc):
                old_page = self.old_doc[page_num]
                output_page = output_doc.new_page(width=old_page.rect.width,
                                                height=old_page.rect.height)
                output_page.show_pdf_page(output_page.rect, self.old_doc, page_num)
                
                # Highlight deletions and modifications in old page
                page_changes = [c for c in changes if c.page_num == page_num and 
                              c.old_bbox is not None]
                for change in page_changes:
                    if change.change_type in ['deletion', 'modification']:
                        rect = fitz.Rect(change.old_bbox)
                        output_page.draw_rect(rect, color=(1, 0, 0), width=2)
                
            # Add new document page
            if page_num < len(self.new_doc):
                new_page = self.new_doc[page_num]
                output_page = output_doc.new_page(width=new_page.rect.width,
                                                height=new_page.rect.height)
                output_page.show_pdf_page(output_page.rect, self.new_doc, page_num)
                
                # Highlight additions and modifications in new page
                page_changes = [c for c in changes if c.page_num == page_num and 
                              c.new_bbox is not None]
                for change in page_changes:
                    if change.change_type in ['addition', 'modification']:
                        rect = fitz.Rect(change.new_bbox)
                        output_page.draw_rect(rect, color=(0, 1, 0), width=2)
                
                # Highlight image changes
                page_image_changes = [c for c in image_changes if c['page_num'] == page_num]
                for change in page_image_changes:
                    rect = fitz.Rect(change['bbox'])
                    output_page.draw_rect(rect, color=(0, 0, 1), width=2)
        
        # Save debug information
        self._save_debug_info(changes, image_changes)
        
        # Save the output PDF
        output_doc.save(output_path)
        
    def _save_debug_info(self, changes: List[Change], image_changes: List[dict]) -> None:
        """Save debug information to JSON files."""
        # Save detailed changes
        changes_data = [asdict(change) for change in changes]
        with open(os.path.join(self.debug_dir, "detailed_changes.json"), "w") as f:
            json.dump(changes_data, f, indent=2)
        
        # Save image changes
        with open(os.path.join(self.debug_dir, "region_comparisons.json"), "w") as f:
            json.dump(image_changes, f, indent=2)

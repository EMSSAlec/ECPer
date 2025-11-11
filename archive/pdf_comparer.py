import tkinter as tk
from tkinter import filedialog, ttk
import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import json
import datetime
import pytesseract
from typing import Tuple, List, Dict, Any
import logging

import difflib

# Set up logging
logging.basicConfig(
    filename='debug_output/error_log.txt',
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PDFProcessor:
    """Handles PDF processing, text extraction, and image recognition"""
    
    def __init__(self):
        self.debug_output_dir = "debug_output"
        os.makedirs(self.debug_output_dir, exist_ok=True)
        
    def extract_page_segments(self, pdf_path: str, segments_x: int = 3, segments_y: int = 3) -> Dict[int, List[Dict[str, Any]]]:
        """
        Extract page segments as images with OCR text
        Returns: Dict[page_number, List[segment_info]]
        Each segment contains:
        - segment_id: str (e.g., 'segment_0_0_0' for top-left segment)
        - image: numpy array of segment image
        - text: str from OCR
        - bbox: List[float] coordinates in PDF
        """
        segments = {}
        try:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                segments[page_num] = []
                
                # Get page dimensions
                page_rect = page.rect
                width = page_rect.width
                height = page_rect.height
                
                # Calculate segment dimensions
                seg_width = width / segments_x
                seg_height = height / segments_y
                
                # Process each segment
                for y in range(segments_y):
                    for x in range(segments_x):
                        # Calculate segment boundaries
                        x0 = x * seg_width
                        y0 = y * seg_height
                        x1 = (x + 1) * seg_width
                        y1 = (y + 1) * seg_height
                        
                        # Create unique segment ID
                        segment_id = f"segment_{page_num}_{y}_{x}"
                        
                        # Get segment as image
                        seg_rect = fitz.Rect(x0, y0, x1, y1)
                        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=seg_rect)
                        
                        # Convert to PIL Image for OCR and perform OCR
                        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                        try:
                            ocr_text = pytesseract.image_to_string(img)
                        except Exception as e:
                            logger.error(f"OCR failed for {segment_id}: {str(e)}")
                            ocr_text = ""

                        # Store segment info (text-only; no image data)
                        segment_info = {
                            'segment_id': segment_id,
                            'text': ocr_text,
                            'bbox': [x0, y0, x1, y1]
                        }
                        
                        segments[page_num].append(segment_info)
                        
                        # Log segment extraction
                        logger.debug(f"Extracted {segment_id} with text length: {len(ocr_text)}")
                
                # Save debug output for page
                debug_path = os.path.join(self.debug_output_dir, f"page_{page_num}_segments.json")
                with open(debug_path, 'w', encoding='utf-8') as f:
                    debug_info = {
                        'page_number': page_num,
                        'segments': [
                            {
                                'segment_id': s['segment_id'],
                                'text': s['text'],
                                'bbox': s['bbox']
                            } for s in segments[page_num]
                        ]
                    }
                    json.dump(debug_info, f, indent=2)
                
                # Note: removed the alternative page-level image segmentation path to avoid
                # duplicating segments and to keep extraction consistent (single path above).
            
            return segments
            
        except Exception as e:
            logger.error(f"Error extracting page segments: {str(e)}")
            raise
    
    def extract_text_and_locations(self, pdf_path: str) -> Dict[int, List[Dict[str, Any]]]:
        """
        Extract text and their locations from PDF pages
        Returns: Dict[page_number, List[text_block_info]]
        """
        text_blocks = {}
        try:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                blocks = page.get_text("dict")["blocks"]
                text_blocks[page_num] = []
                
                for b in blocks:
                    if "lines" in b:
                        for line in b["lines"]:
                            for span in line["spans"]:
                                text_blocks[page_num].append({
                                    'text': span['text'],
                                    'bbox': span['bbox'],
                                    'font': span['font']
                                })
            
            # Save debug output
            with open(os.path.join(self.debug_output_dir, "text_blocks.json"), "w") as f:
                json.dump(text_blocks, f, indent=4)
                
            return text_blocks
        
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {str(e)}")
            raise

    def extract_images(self, pdf_path: str) -> Dict[int, List[Dict[str, Any]]]:
        """
        Extract images and their locations from PDF pages
        Returns: Dict[page_number, List[image_info]]
        """
        images = {}
        try:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                images[page_num] = []
                
                # First get a list of all images on the page
                img_list = page.get_images(full=True)
                
                for img_index, img_info in enumerate(img_list):
                    # img_info structure: (xref, smask, width, height, bpc, colorspace, ...)
                    xref = img_info[0]
                    try:
                        base_image = doc.extract_image(xref)
                        if base_image:
                            image_bytes = base_image["image"]
                            # Find all instances of this image on the page
                            pix = fitz.Pixmap(doc, xref)
                            instances = page.get_image_info(name=xref)  # Get all instances of this image
                            
                            for inst in instances:
                                # Get the rectangle where this instance appears
                                image_rect = fitz.Rect(inst["bbox"])
                                
                                images[page_num].append({
                                    'image_data': image_bytes,
                                    'bbox': [image_rect.x0, image_rect.y0, image_rect.x1, image_rect.y1],
                                    'index': img_index,
                                    'width': inst["width"],
                                    'height': inst["height"]
                                })
                            
                    except Exception as img_error:
                        logger.warning(f"Could not extract image {xref} on page {page_num}: {str(img_error)}")
                        continue
            
            return images
        
        except Exception as e:
            logger.error(f"Error extracting images from PDF: {str(e)}")
            raise

class PDFComparer:
    """Handles comparison between two PDFs"""
    
    def __init__(self):
        self.processor = PDFProcessor()
    
    def compare_documents(self, old_pdf: str, new_pdf: str) -> Dict[str, Any]:
        """
        Compare two PDF documents and return differences
        """
        try:
            # Extract content using both methods
            # old_segments = self.processor.extract_page_segments(old_pdf)
            # new_segments = self.processor.extract_page_segments(new_pdf)
            
            # Compare segments first (more accurate for structured content)
            # segment_changes = self._compare_segments(old_segments, new_segments)
            
            # Also get traditional text extraction as backup
            old_text = self.processor.extract_text_and_locations(old_pdf)
            new_text = self.processor.extract_text_and_locations(new_pdf)
            
            # Compare using traditional method
            text_changes = self._compare_text(old_text, new_text)
            # Image-based comparison disabled by default (reverted). Keep hook but do not run.
            image_changes = []
            new_pages = self._detect_new_pages(old_pdf, new_pdf)
            
            # Combine and deduplicate changes
            # combined_changes = self._combine_changes(segment_changes, text_changes)
            
            differences = {
                'text_changes': text_changes,
                'image_changes': image_changes,
                'new_pages': new_pages
            }
            
            # Log detailed changes
            self._log_detailed_changes(old_pdf, new_pdf, differences)
            
            return differences
            
        except Exception as e:
            logger.error(f"Error comparing documents: {str(e)}")
            raise
    
    def _compare_text(self, old_text: Dict[int, List[Dict]], new_text: Dict[int, List[Dict]]) -> List[Dict]:
        """Compare text content between documents with improved accuracy"""
        changes = []
        
        # Compare text blocks
        common_pages = set(old_text.keys()) & set(new_text.keys())
        
        for page in common_pages:
            old_blocks = old_text[page]
            new_blocks = new_text[page]
            
            # Sort blocks by vertical position for better context matching
            old_blocks.sort(key=lambda x: (x['bbox'][1], x['bbox'][0]))
            new_blocks.sort(key=lambda x: (x['bbox'][1], x['bbox'][0]))
            
            # Create block groups based on proximity
            old_groups = self._group_blocks_by_proximity(old_blocks)
            new_groups = self._group_blocks_by_proximity(new_blocks)
            
            # Compare text groups
            for old_group in old_groups:
                old_group_text = ' '.join(block['text'] for block in old_group)
                best_match = None
                best_match_ratio = 0
                
                # Find the best matching group in the new document
                for new_group in new_groups:
                    new_group_text = ' '.join(block['text'] for block in new_group)
                    
                    # Calculate similarity ratio
                    similarity = self._calculate_similarity(old_group_text, new_group_text)
                    
                    if similarity > best_match_ratio:
                        best_match_ratio = similarity
                        best_match = new_group
                
                # If we found a similar group but it's not identical
                if best_match and best_match_ratio > 0.7 and best_match_ratio < 1.0:
                    # Compare individual blocks within the groups
                    old_parts = self._split_into_parts(old_group)
                    new_parts = self._split_into_parts(best_match)
                    
                    for old_part, new_part in zip(old_parts, new_parts):
                        if old_part != new_part and old_part[1] and new_part[1]:  # Only compare non-empty parts
                            # Record the change
                            changes.append({
                                'type': 'modification',
                                'page': page,
                                'old_content': old_part[1],
                                'new_content': new_part[1],
                                'bbox': old_part[0]['bbox']
                            })
                
                # If no good match was found, mark as deletion
                elif best_match_ratio < 0.7:
                    for block in old_group:
                        changes.append({
                            'type': 'deletion',
                            'page': page,
                            'content': block['text'],
                            'bbox': block['bbox']
                        })
            
            # Find additions (new groups that don't match any old groups)
            for new_group in new_groups:
                new_group_text = ' '.join(block['text'] for block in new_group)
                found_match = False
                
                for old_group in old_groups:
                    old_group_text = ' '.join(block['text'] for block in old_group)
                    if self._calculate_similarity(old_group_text, new_group_text) > 0.7:
                        found_match = True
                        break
                
                if not found_match:
                    for block in new_group:
                        changes.append({
                            'type': 'addition',
                            'page': page,
                            'content': block['text'],
                            'bbox': block['bbox']
                        })
        
        return changes
    
    def _group_blocks_by_proximity(self, blocks: List[Dict], proximity_threshold: float = 20.0) -> List[List[Dict]]:
        """Group blocks that are close to each other"""
        if not blocks:
            return []
            
        groups = []
        current_group = [blocks[0]]
        
        for i in range(1, len(blocks)):
            prev_block = blocks[i-1]
            curr_block = blocks[i]
            
            # Check if blocks are on the same line or very close
            vertical_distance = abs(curr_block['bbox'][1] - prev_block['bbox'][1])
            horizontal_distance = curr_block['bbox'][0] - prev_block['bbox'][2]
            
            if vertical_distance <= proximity_threshold and horizontal_distance <= proximity_threshold * 2:
                current_group.append(curr_block)
            else:
                groups.append(current_group)
                current_group = [curr_block]
        
        if current_group:
            groups.append(current_group)
        
        return groups
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity ratio between two texts"""
        import difflib
        return difflib.SequenceMatcher(None, text1, text2).ratio()
        
    def _compare_segments(self, old_segments: Dict[int, List[Dict]], new_segments: Dict[int, List[Dict]]) -> List[Dict]:
        """Compare PDF segments using OCR text and image similarity"""
        changes = []
        
        common_pages = set(old_segments.keys()) & set(new_segments.keys())
        
        for page in common_pages:
            old_page_segments = old_segments[page]
            new_page_segments = new_segments[page]
            
            # Compare corresponding segments
            for old_seg, new_seg in zip(old_page_segments, new_page_segments):
                # Extract segment IDs for better tracking
                old_id = old_seg.get('segment_id', '')  # e.g. segment_0_0_0
                new_id = new_seg.get('segment_id', '')
                
                if old_id != new_id:
                    logger.warning(f"Segment mismatch: {old_id} vs {new_id}")
                    continue
                
                # Skip empty segments
                if not old_seg['text'].strip() and not new_seg['text'].strip():
                    continue
                
                # Compare OCR text with normalized whitespace
                old_text = ' '.join(old_seg['text'].split())
                new_text = ' '.join(new_seg['text'].split())
                text_similarity = self._calculate_similarity(old_text, new_text)
                
                # Compare using OCR text only (reverting image-based checks)
                try:
                    if text_similarity < 0.9:
                        changes.append({
                            'type': 'modification',
                            'page': page,
                            'segment_id': old_id,
                            'old_content': old_text,
                            'new_content': new_text,
                            'bbox': old_seg.get('bbox', [0, 0, 0, 0]),
                            'similarity_scores': {
                                'text': text_similarity
                            }
                        })
                except Exception as e:
                    logger.warning(f"Error during segment text comparison: {str(e)}")
        
        return changes
    
    def _combine_changes(self, segment_changes: List[Dict], text_changes: List[Dict]) -> List[Dict]:
        """Combine and deduplicate changes from different detection methods"""
        combined = []
        seen_bboxes = set()
        
        # First add segment changes (they're usually more accurate)
        for change in segment_changes:
            bbox_key = tuple(change['bbox'])
            if bbox_key not in seen_bboxes:
                combined.append(change)
                seen_bboxes.add(bbox_key)
        
        # Then add text changes that don't overlap with segment changes
        for change in text_changes:
            bbox_key = tuple(change['bbox'])
            if bbox_key not in seen_bboxes:
                # Check for overlap with existing changes
                overlaps = False
                for existing in combined:
                    if self._bboxes_overlap(change['bbox'], existing['bbox']):
                        overlaps = True
                        break
                
                if not overlaps:
                    combined.append(change)
                    seen_bboxes.add(bbox_key)
        
        return combined
    
    def _bboxes_overlap(self, bbox1: List[float], bbox2: List[float]) -> bool:
        """Check if two bounding boxes overlap"""
        def range_overlap(a_min, a_max, b_min, b_max):
            return (a_min <= b_max) and (b_min <= a_max)
        
        x_overlap = range_overlap(bbox1[0], bbox1[2], bbox2[0], bbox2[2])
        y_overlap = range_overlap(bbox1[1], bbox1[3], bbox2[1], bbox2[3])
        return x_overlap and y_overlap
    
    def _split_into_parts(self, group: List[Dict]) -> List[Tuple[Dict, str]]:
        """Split a group of blocks into comparable parts"""
        parts = []
        for block in group:
            # Split text into parts that might change independently
            text_parts = block['text'].split()
            if len(text_parts) == 1:
                parts.append((block, block['text']))
            else:
                # For multi-word texts, also consider individual words
                for part in text_parts:
                    parts.append((block, part))
        return parts

    def _compare_images(self, old_images: Dict[int, List[Dict]], new_images: Dict[int, List[Dict]]) -> List[Dict]:
        """Compare images between documents using feature detection"""
        changes = []
        
        # Compare images on common pages
        common_pages = set(old_images.keys()) & set(new_images.keys())
        
        for page in common_pages:
            old_page_images = old_images[page]
            new_page_images = new_images[page]
            
            # Compare each image using feature detection
            for old_img in old_page_images:
                found_match = False
                old_np = np.frombuffer(old_img['image_data'], np.uint8)
                old_cv = cv2.imdecode(old_np, cv2.IMREAD_COLOR)
                
                for new_img in new_page_images:
                    new_np = np.frombuffer(new_img['image_data'], np.uint8)
                    new_cv = cv2.imdecode(new_np, cv2.IMREAD_COLOR)
                    
                    # Use SIFT for feature detection
                    sift = cv2.SIFT_create()
                    kp1, des1 = sift.detectAndCompute(old_cv, None)
                    kp2, des2 = sift.detectAndCompute(new_cv, None)
                    
                    if des1 is not None and des2 is not None:
                        # Use FLANN matcher
                        FLANN_INDEX_KDTREE = 1
                        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
                        search_params = dict(checks=50)
                        flann = cv2.FlannBasedMatcher(index_params, search_params)
                        matches = flann.knnMatch(des1, des2, k=2)
                        
                        # Apply ratio test
                        good_matches = []
                        for m, n in matches:
                            if m.distance < 0.7 * n.distance:
                                good_matches.append(m)
                        
                        if len(good_matches) > 10:  # Threshold for considering images similar
                            found_match = True
                            break
                
                if not found_match:
                    changes.append({
                        'type': 'image_changed',
                        'page': page,
                        'bbox': old_img['bbox']
                    })
        
        return changes

    def _detect_new_pages(self, old_pdf: str, new_pdf: str) -> List[int]:
        """Detect newly added pages"""
        old_doc = fitz.open(old_pdf)
        new_doc = fitz.open(new_pdf)
        
        old_page_count = len(old_doc)
        new_page_count = len(new_doc)
        
        new_pages = []
        if new_page_count > old_page_count:
            new_pages = list(range(old_page_count, new_page_count))
        
        return new_pages

    def _log_detailed_changes(self, old_pdf: str, new_pdf: str, differences: Dict[str, Any]):
        """Log detailed changes in a structured JSON format"""
        try:
            # Create a detailed changes log
            detailed_changes = {
                'comparison_info': {
                    'old_file': os.path.basename(old_pdf),
                    'new_file': os.path.basename(new_pdf),
                    'timestamp': datetime.datetime.now().isoformat(),
                },
                'text_changes': [],
                'image_changes': [],
                'new_pages': differences['new_pages'],
                'statistics': {
                    'total_text_changes': len(differences['text_changes']),
                    'total_image_changes': len(differences['image_changes']),
                    'new_pages_count': len(differences['new_pages']),
                }
            }

            # Group text changes by page
            changes_by_page = {}
            for change in differences['text_changes']:
                page_num = change['page']
                if page_num not in changes_by_page:
                    changes_by_page[page_num] = []
                
                change_entry = {
                    'type': change['type'],
                    'location': {
                        'bbox': change['bbox'],
                        'page': page_num
                    }
                }
                
                # Add specific details based on change type
                if change['type'] == 'modification':
                    change_entry.update({
                        'old_content': change['old_content'],
                        'new_content': change['new_content'],
                        'similarity_score': self._calculate_similarity(change['old_content'], change['new_content'])
                    })
                else:
                    change_entry['content'] = change['content']
                
                changes_by_page[page_num].append(change_entry)

            # Sort changes by page and add to detailed log
            for page_num in sorted(changes_by_page.keys()):
                page_changes = {
                    'page_number': page_num,
                    'changes': sorted(changes_by_page[page_num], 
                                   key=lambda x: (x['location']['bbox'][1], x['location']['bbox'][0]))
                }
                detailed_changes['text_changes'].append(page_changes)

            # Add image changes
            for change in differences['image_changes']:
                detailed_changes['image_changes'].append({
                    'type': change['type'],
                    'page': change['page'],
                    'location': {
                        'bbox': change['bbox']
                    }
                })

            # Calculate statistics for potential false positives
            text_changes = differences['text_changes']
            detailed_changes['statistics'].update({
                'modification_changes': len([c for c in text_changes if c['type'] == 'modification']),
                'deletion_changes': len([c for c in text_changes if c['type'] == 'deletion']),
                'addition_changes': len([c for c in text_changes if c['type'] == 'addition']),
                'high_similarity_changes': len([
                    c for c in text_changes 
                    if c['type'] == 'modification' 
                    and self._calculate_similarity(c['old_content'], c['new_content']) > 0.8
                ])
            })

            # Save to file
            log_path = os.path.join(self.processor.debug_output_dir, 'detailed_changes.json')
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(detailed_changes, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Detailed changes log saved to {log_path}")

        except Exception as e:
            logger.error(f"Error creating detailed changes log: {str(e)}")

class PDFAnnotator:
    """Handles PDF annotation and generation of the final combined document"""
    
    def __init__(self):
        self.content_change_color = (1, 0, 0)  # Red
        self.new_content_color = (0, 0, 1)     # Blue
        self.debug_output_dir = "debug_output"
        os.makedirs(self.debug_output_dir, exist_ok=True)
    
    def extract_region_image(self, pdf_path: str, page_num: int, bbox: List[float], output_path: str):
        """Extract a high-resolution image of a specific region from a PDF page using exact highlight box dimensions"""
        try:
            doc = fitz.open(pdf_path)
            page = doc[page_num]
            
            # Create a higher resolution matrix for better OCR
            zoom = 26.0  # Even higher resolution for better character recognition
            matrix = fitz.Matrix(zoom, zoom)
            
            # Add small padding for OCR (0.5 points on each side)
            padding = 0.5
            extract_rect = fitz.Rect(
                max(0, bbox[0] - padding),  # Ensure we don't go off page
                max(0, bbox[1] - padding),
                min(page.rect.width, bbox[2] + padding),
                min(page.rect.height, bbox[3] + padding)
            )
            
            # Get the region as an image
            pix = page.get_pixmap(matrix=matrix, clip=extract_rect)
            pix.save(output_path)
            
            return True
        except Exception as e:
            logger.error(f"Error extracting region image: {str(e)}")
            return False

    def _check_overlap(self, bbox1: List[float], bbox2: List[float], threshold: float = 0.5) -> bool:
        """Check if two bounding boxes overlap significantly"""
        def get_intersection_area(box1, box2):
            x1 = max(box1[0], box2[0])
            y1 = max(box1[1], box2[1])
            x2 = min(box1[2], box2[2])
            y2 = min(box1[3], box2[3])
            if x2 <= x1 or y2 <= y1:
                return 0
            return (x2 - x1) * (y2 - y1)
        
        def get_box_area(box):
            return (box[2] - box[0]) * (box[3] - box[1])
        
        intersection = get_intersection_area(bbox1, bbox2)
        area1 = get_box_area(bbox1)
        area2 = get_box_area(bbox2)
        smaller_area = min(area1, area2)
        
        return intersection / smaller_area > threshold if smaller_area > 0 else False

    def extract_and_compare_regions(self, old_pdf: str, new_pdf: str, differences: Dict[str, Any]) -> Dict[str, Any]:
        """Extract and compare text from corresponding regions in old and new PDFs"""
        try:
            # Create output directory if it doesn't exist
            debug_dir = os.path.join(self.debug_output_dir, "region_images")
            os.makedirs(debug_dir, exist_ok=True)
            
            # Store OCR results
            region_comparisons = {
                'regions': [],
                'removed_changes': []
            }
            
            # Track processed regions to avoid duplicates
            processed_regions = []
            
            # Process each text change
            for i, change in enumerate(differences['text_changes']):
                if change['type'] == 'modification':
                    # Check if this region overlaps with any previously processed regions
                    should_skip = False
                    current_bbox = change['bbox']
                    current_page = change['page']
                    
                    for proc_page, proc_bbox in processed_regions:
                        if proc_page == current_page and self._check_overlap(proc_bbox, current_bbox):
                            should_skip = True
                            break
                    
                    if should_skip:
                        continue
                        
                    # Add to processed regions
                    processed_regions.append((current_page, current_bbox))
                    
                    # Extract images for both old and new versions
                    old_img_path = os.path.join(debug_dir, f"from_{i+1}.png")
                    new_img_path = os.path.join(debug_dir, f"to_{i+1}.png")
                    
                    # Extract slightly larger region for better context
                    bbox_with_padding = [
                        current_bbox[0] - 5,  # Add 5 points padding
                        current_bbox[1] - 5,
                        current_bbox[2] + 5,
                        current_bbox[3] + 5
                    ]
                    
                    self.extract_region_image(old_pdf, change['page'], bbox_with_padding, old_img_path)
                    self.extract_region_image(new_pdf, change['page'], bbox_with_padding, new_img_path)
                    
                    # Configure Tesseract for better single character detection
                    config = '--psm 6 --oem 3'  # PSM 6: Assume uniform block of text
                    
                    # Extract text from images with enhanced configuration
                    old_text = pytesseract.image_to_string(
                        Image.open(old_img_path),
                        config=config,
                        lang='eng'
                    ).strip()
                    new_text = pytesseract.image_to_string(
                        Image.open(new_img_path),
                        config=config,
                        lang='eng'
                    ).strip()
                    
                    # Special handling for very short text (potential single characters)
                    if len(old_text) <= 1 or len(new_text) <= 1:
                        # Try alternative PSM mode for single characters
                        config_single = '--psm 10 --oem 3'  # PSM 10: Treat image as single character
                        old_text_alt = pytesseract.image_to_string(
                            Image.open(old_img_path),
                            config=config_single,
                            lang='eng'
                        ).strip()
                        new_text_alt = pytesseract.image_to_string(
                            Image.open(new_img_path),
                            config=config_single,
                            lang='eng'
                        ).strip()
                        
                        # Use alternative result if it seems better
                        if old_text_alt and (not old_text or len(old_text_alt) < len(old_text)):
                            old_text = old_text_alt
                        if new_text_alt and (not new_text or len(new_text_alt) < len(new_text)):
                            new_text = new_text_alt
                    
                    # Compare texts
                    comparison = {
                        'region_id': i + 1,
                        'page': change['page'],
                        'bbox': change['bbox'],
                        'from_image': os.path.basename(old_img_path),
                        'to_image': os.path.basename(new_img_path),
                        'from_text': old_text,
                        'to_text': new_text,
                        'texts_match': old_text == new_text
                    }
                    
                    region_comparisons['regions'].append(comparison)
                    
                    # If texts match, mark change for removal
                    if old_text == new_text:
                        region_comparisons['removed_changes'].append(i)
                        logger.info(f"Region {i+1} texts match - marking for removal")
            
            # Save comparison results
            comparison_path = os.path.join(self.debug_output_dir, "region_comparisons.json")
            with open(comparison_path, 'w', encoding='utf-8') as f:
                json.dump(region_comparisons, f, indent=2)
            
            return region_comparisons
        
        except Exception as e:
            logger.error(f"Error in region extraction and comparison: {str(e)}")
            return {'regions': [], 'removed_changes': []}

    def create_combined_pdf(self, old_pdf: str, new_pdf: str, differences: Dict[str, Any], output_path: str):
        """
        Create a combined PDF with highlighted differences
        """
        try:
            # First compare regions and filter out false positives
            region_results = self.extract_and_compare_regions(old_pdf, new_pdf, differences)
            
            # Remove changes that were identified as false positives
            if region_results['removed_changes']:
                changes_to_keep = [
                    change for i, change in enumerate(differences['text_changes'])
                    if i not in region_results['removed_changes']
                ]
                differences['text_changes'] = changes_to_keep
            
            old_doc = fitz.open(old_pdf)
            new_doc = fitz.open(new_pdf)
            output_doc = fitz.open()
            
            # Combine pages alternately with annotations
            max_pages = max(len(old_doc), len(new_doc))
            
            for i in range(max_pages):
                # Add old document page if available
                if i < len(old_doc):
                    page = output_doc.new_page(width=old_doc[i].rect.width, 
                                             height=old_doc[i].rect.height)
                    page.show_pdf_page(page.rect, old_doc, i)
                    self._annotate_page(page, differences, i, is_old=True)
                
                # Add new document page if available
                if i < len(new_doc):
                    page = output_doc.new_page(width=new_doc[i].rect.width,
                                             height=new_doc[i].rect.height)
                    page.show_pdf_page(page.rect, new_doc, i)
                    self._annotate_page(page, differences, i, is_old=False)
            
            # Save the combined document
            output_doc.save(output_path)
            
        except Exception as e:
            logger.error(f"Error creating combined PDF: {str(e)}")
            raise

    def _annotate_page(self, page: fitz.Page, differences: Dict[str, Any], page_num: int, is_old: bool):
        """Add annotations to a page based on detected differences"""
        
        # Annotate text changes
        for change in differences['text_changes']:
            if change['page'] == page_num:
                # Determine color and annotation text based on change type
                if change['type'] == 'modification':
                    color = self.content_change_color
                    if is_old:
                        annotation_text = f"Changed from: {change['old_content']}"
                    else:
                        annotation_text = f"Changed to: {change['new_content']}"
                else:
                    color = self.content_change_color if change['type'] == 'deletion' else self.new_content_color
                    annotation_text = f"{change['type']}: {change['content']}"
                
                # Only show appropriate changes on each page
                if ((is_old and change['type'] in ['deletion', 'modification']) or 
                    (not is_old and change['type'] in ['addition', 'modification'])):
                    
                    content_to_find = change['new_content'] if not is_old else change['old_content']
                    
                    # Special handling for document title/header text
                    if "BTR" in content_to_find:
                        # Search in a larger area for header text
                        search_rect = fitz.Rect(
                            0,  # Start from left edge
                            0,  # Start from top
                            page.rect.width,  # Full page width
                            100  # First 100 points from top
                        )
                        text_dict = page.get_text("dict", clip=search_rect)
                    else:
                        # Normal text search within the change bbox
                        bbox = change['bbox']
                        search_rect = fitz.Rect(bbox)
                        text_dict = page.get_text("dict", clip=search_rect)
                    
                    # Initialize rectangle to original bbox
                    rect = fitz.Rect(change['bbox'])
                    
                    if text_dict.get("blocks"):
                        # Find the most precise text location
                        text_bbox = None
                        best_match_ratio = 0
                        
                        for block in text_dict["blocks"]:
                            if "lines" in block:
                                for line in block["lines"]:
                                    for span in line["spans"]:
                                        # Use fuzzy matching for better text location
                                        ratio = difflib.SequenceMatcher(
                                            None, 
                                            content_to_find.strip(), 
                                            span["text"].strip()
                                        ).ratio()
                                        if ratio > best_match_ratio and ratio > 0.8:
                                            best_match_ratio = ratio
                                            text_bbox = span["bbox"]
                        
                        if text_bbox:
                            # Use the refined text position with proper padding
                            rect = fitz.Rect(text_bbox)
                            # Add padding proportional to font size
                            padding = min(2, rect.height * 0.1)
                            rect.x0 -= padding
                            rect.y0 -= padding
                            rect.x1 += padding
                            rect.y1 += padding
                    
                    # Draw the highlight box
                    page.draw_rect(rect, color=color, fill_opacity=0.3)
                    
                    # Add comment annotation
                    annot = page.add_text_annot(rect.tl, annotation_text)
                    annot.set_colors(stroke=color)
                    annot.update()
        
        # Annotate image changes
        for change in differences['image_changes']:
            if change['page'] == page_num:
                rect = fitz.Rect(change['bbox'])
                page.draw_rect(rect, color=self.content_change_color, fill_opacity=0.3)
                
                # Add comment annotation
                annot = page.add_text_annot(rect.tl, "Image changed")
                annot.set_colors(stroke=self.content_change_color)
                annot.update()
        
        # Highlight new pages
        if page_num in differences['new_pages'] and not is_old:
            rect = page.rect
            page.draw_rect(rect, color=self.new_content_color, fill_opacity=0.1)
            
            # Add comment annotation
            annot = page.add_text_annot(rect.tl, "New page")
            annot.set_colors(stroke=self.new_content_color)
            annot.update()

class PDFComparerGUI:
    """Main GUI application"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("PDF Comparer")
        self.root.geometry("800x600")
        
        self.old_pdf_path = None
        self.new_pdf_path = None
        self.output_folder = None
        
        self.comparer = PDFComparer()
        self.annotator = PDFAnnotator()
        
        self._create_gui()
    
    def _create_gui(self):
        """Create the GUI elements"""
        # Create main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # File selection frame
        file_frame = ttk.LabelFrame(main_frame, text="File Selection", padding="5")
        file_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E))
        
        # Old PDF selection
        ttk.Label(file_frame, text="Old PDF:").grid(row=0, column=0, sticky=tk.W)
        self.old_pdf_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.old_pdf_var, width=50).grid(row=0, column=1, padx=5)
        ttk.Button(file_frame, text="Browse", command=self._browse_old_pdf).grid(row=0, column=2)
        
        # New PDF selection
        ttk.Label(file_frame, text="New PDF:").grid(row=1, column=0, sticky=tk.W)
        self.new_pdf_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.new_pdf_var, width=50).grid(row=1, column=1, padx=5)
        ttk.Button(file_frame, text="Browse", command=self._browse_new_pdf).grid(row=1, column=2)
        
        # Output folder selection
        ttk.Label(file_frame, text="Output Folder:").grid(row=2, column=0, sticky=tk.W)
        self.output_folder_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.output_folder_var, width=50).grid(row=2, column=1, padx=5)
        ttk.Button(file_frame, text="Browse", command=self._browse_output_folder).grid(row=2, column=2)
        
        # Compare button
        ttk.Button(main_frame, text="Compare PDFs", command=self._compare_pdfs).grid(row=1, column=0, columnspan=2, pady=10)
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(main_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        # Status label
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(main_frame, textvariable=self.status_var).grid(row=3, column=0, columnspan=2)
    
    def _browse_old_pdf(self):
        """Browse for old PDF file"""
        filename = filedialog.askopenfilename(filetypes=[("PDF files", "*.pdf")])
        if filename:
            self.old_pdf_path = filename
            self.old_pdf_var.set(filename)
    
    def _browse_new_pdf(self):
        """Browse for new PDF file"""
        filename = filedialog.askopenfilename(filetypes=[("PDF files", "*.pdf")])
        if filename:
            self.new_pdf_path = filename
            self.new_pdf_var.set(filename)
    
    def _browse_output_folder(self):
        """Browse for output folder"""
        folder = filedialog.askdirectory()
        if folder:
            self.output_folder = folder
            self.output_folder_var.set(folder)
    
    def _compare_pdfs(self):
        """Compare PDFs and generate output"""
        if not all([self.old_pdf_path, self.new_pdf_path, self.output_folder]):
            self.status_var.set("Please select all required files and output folder")
            return
        
        try:
            self.status_var.set("Comparing PDFs...")
            self.progress_var.set(20)
            self.root.update()
            
            # Compare documents
            differences = self.comparer.compare_documents(self.old_pdf_path, self.new_pdf_path)
            self.progress_var.set(60)
            self.root.update()
            
            # Generate output filename
            output_filename = os.path.join(
                self.output_folder,
                f"comparison_result_{os.path.basename(self.new_pdf_path)}"
            )
            
            # Create annotated PDF
            self.annotator.create_combined_pdf(
                self.old_pdf_path,
                self.new_pdf_path,
                differences,
                output_filename
            )
            
            self.progress_var.set(100)
            self.status_var.set(f"Comparison complete! Output saved to: {output_filename}")
            
        except Exception as e:
            logger.error(f"Error in PDF comparison: {str(e)}")
            self.status_var.set(f"Error: {str(e)}")

def main():
    root = tk.Tk()
    app = PDFComparerGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
import re
import os
import tempfile
from typing import List,Dict,Optional
import requests
import fitz
import shutil
from config import config

class PDFProcessor:
    """
    Handles PDF downloading and text extraction
    """
    SECTION_PATTERNS = [
        (r"^abstract\s*$", "abstract"),
        (r"^1\.?\s*introduction", "introduction"),
        (r"^2\.?\s*(?:related\s+work|background)", "related_work"),
        (r"^\d+\.?\s*(?:method|approach|methodology)", "methods"),
        (r"^\d+\.?\s*(?:experiment|evaluation|results)", "experiments"),
        (r"^\d+\.?\s*(?:discussion)", "discussion"),
        (r"^\d+\.?\s*(?:conclusion|summary)", "conclusion"),
        (r"^\d+\.?\s*(?:limitation)", "limitations"),
        (r"^(?:references|bibliography)", "references"),
        (r"^(?:appendix|supplementary)", "appendix"),
    ]

    def __init__(self):
        # intialize pdf processor
        self.temp_dir = tempfile.mkdtemp()

    def download_pdf(self,url,paper_id):
        try:
            # Handle arXiv URLs
            if "arxiv.org" in url:
                # Convert abstract URL to PDF URL if needed
                if "/abs/" in url:
                    url = url.replace("/abs/", "/pdf/") + ".pdf"
                elif not url.endswith(".pdf"):
                    url = url + ".pdf"
            
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Save to temp file
            pdf_path = os.path.join(self.temp_dir, f"{paper_id}.pdf")
            with open(pdf_path, "wb") as f:
                f.write(response.content)
            
            return pdf_path
            
        except Exception as e:
            print(f"Error downloading PDF {url}: {e}")
            return None
    
    def text_extraction(self,pdf_path):
        """
        Extracting text from PDFs
        """
        try:
            doc = fitz.open(pdf_path)
            text_parts = []
            
            for page in doc:
                text_parts.append(page.get_text())

            doc.close()
            return '\n'.join(text_parts)
        except Exception as e:
            print(f'Error extracting text from {pdf_path}')
            return ""
    
    def section_identification(self,text):
        text_lower = text.lower().strip()

        for pattern,section_name in self.SECTION_PATTERNS:
            if re.match(pattern,text_lower,re.IGNORECASE):
                return section_name
        
        return 'body'

    def cleaning(self):
        """
        clean up temporary directory
        """
        try:
            shutil.rmtree(self.temp_dir)
        except:
            pass
    
    def process_paper(self,url,paper_id):
        # download the pdf
        pdf_path = self.download_pdf(url,paper_id)
        if not pdf_path:
            return '',[]
        
        # extract the text 
        text = self.text_extraction(pdf_path)
        if not text:
            return '',[]
        
        # create the chunks 
        chunks = self.chunking(text)

        # clean up 
        try:
            os.remove(pdf_path)
        except:
            pass

        return text,chunks
    
    def chunking(
            self,
            text,
            chunk_size = None,
            overlap = None
    ):
        chunk_size = chunk_size or config.CHUNK_SIZE
        overlap = overlap or config.OVERLAP

        # split the text into paragraphs 
        paragraphs = text.split('\n\n')
        paragraphs = [p.strip() for p in paragraphs]

        curr_section = 'abstract'
        chunks = []
        curr_chunk = ''

        for para in paragraphs:
            first_line = para.split('\n')[0] if para else ''
            detecting_section = self.section_identification(first_line)
            if detecting_section != 'body':
                curr_section = detecting_section
            
            """
            skip reference and appendix section as 
            they contribute as noise
            """
            if curr_section in ['references','appendix']:
                continue

            if len(curr_chunk) + len(para) <= chunk_size:
                curr_chunk += para + '\n\n'
            else:
                # if chunk is non empty:
                if curr_chunk.strip():
                    chunks.append({
                        'text':curr_chunk.strip(),
                        'section':curr_section
                    })
                
                if len(curr_chunk) > overlap:
                    curr_chunk = curr_chunk[-overlap:] + para + "\n\n"
                else:
                    curr_chunk = para + "\n\n"

        if curr_chunk.strip():
            chunks.append({
                    'text':curr_chunk.strip(),
                    'section':curr_section
            })

        return chunks
                
pdf_processor = PDFProcessor()  
    

    
    
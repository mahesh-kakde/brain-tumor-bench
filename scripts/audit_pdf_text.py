import sys
from pypdf import PdfReader

def audit_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    print(f"Total pages: {len(reader.pages)}")
    
    # We can inspect visitor or raw contents for color operations and text
    # In PDF, text color can be set via `g` (gray), `rg` (RGB non-stroking), or `k` (CMYK)
    # White in gray is `1 g` or `1.0 g`
    # White in RGB is `1 1 1 rg`
    
    total_white_snippets = 0
    for page_num, page in enumerate(reader.pages):
        print(f"\n--- Page {page_num + 1} ---")
        contents = page.get_contents()
        if contents is None:
            continue
        
        # contents can be an array of streams or a single stream
        if not isinstance(contents, list):
            contents = [contents]
            
        page_white_found = False
        for c in contents:
            data = c.get_data().decode('latin-1', errors='ignore')
            # Look for 1 g or 1 1 1 rg followed by text showing operators Tj or TJ
            lines = data.split('\n')
            current_color = None
            for line in lines:
                tokens = line.strip().split()
                if not tokens:
                    continue
                if tokens[-1] == 'g':
                    try:
                        gray_val = float(tokens[0])
                        current_color = ('gray', gray_val)
                    except ValueError:
                        pass
                elif tokens[-1] == 'rg':
                    try:
                        r, g, b = float(tokens[0]), float(tokens[1]), float(tokens[2])
                        current_color = ('rgb', r, g, b)
                    except ValueError:
                        pass
                elif tokens[-1] in ('Tj', 'TJ', "'", '"'):
                    is_white = False
                    if current_color:
                        if current_color[0] == 'gray' and current_color[1] > 0.95:
                            is_white = True
                        elif current_color[0] == 'rgb' and current_color[1] > 0.95 and current_color[2] > 0.95 and current_color[3] > 0.95:
                            is_white = True
                    if is_white:
                        print(f"  Suspicious white text operator: color={current_color}, line={line[:100]}")
                        page_white_found = True
                        total_white_snippets += 1
                        
        if not page_white_found:
            print("  No white text detected.")
            
    print(f"\nAudit complete. Total suspicious white text occurrences: {total_white_snippets}")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "paper/main.pdf"
    audit_pdf(path)
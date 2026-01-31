#!/usr/bin/env python3
"""
Generate PDF report from markdown
This script converts the markdown report to PDF format
"""

import os
import subprocess
import sys

def check_pandoc():
    """Check if pandoc is installed"""
    try:
        subprocess.run(['pandoc', '--version'], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

def generate_pdf():
    """Generate PDF from markdown report"""
    input_file = "project_report_with_images.md"
    output_file = "SVM_Text_Classification_Report.pdf"
    
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found!")
        return False
    
    if not check_pandoc():
        print("Error: pandoc is not installed!")
        print("Please install pandoc to generate PDF:")
        print("- Windows: Download from https://pandoc.org/installing.html")
        print("- macOS: brew install pandoc")
        print("- Linux: sudo apt-get install pandoc")
        return False
    
    try:
        # Generate PDF with pandoc
        cmd = [
            'pandoc',
            input_file,
            '-o', output_file,
            '--pdf-engine=xelatex',
            '--toc',
            '--toc-depth=3',
            '--number-sections',
            '-V', 'geometry:margin=1in',
            '-V', 'fontsize=11pt',
            '-V', 'documentclass=article'
        ]
        
        print("Generating PDF report...")
        subprocess.run(cmd, check=True)
        print(f"PDF report generated successfully: {output_file}")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"Error generating PDF: {e}")
        print("Trying alternative method without XeLaTeX...")
        
        # Try with default PDF engine
        try:
            cmd_alt = [
                'pandoc',
                input_file,
                '-o', output_file,
                '--toc',
                '--toc-depth=3',
                '--number-sections',
                '-V', 'geometry:margin=1in',
                '-V', 'fontsize=11pt'
            ]
            
            subprocess.run(cmd_alt, check=True)
            print(f"PDF report generated successfully: {output_file}")
            return True
            
        except subprocess.CalledProcessError as e2:
            print(f"Error with alternative method: {e2}")
            return False

def generate_html():
    """Generate HTML version as fallback"""
    input_file = "project_report_with_images.md"
    output_file = "SVM_Text_Classification_Report.html"
    
    try:
        cmd = [
            'pandoc',
            input_file,
            '-o', output_file,
            '--toc',
            '--toc-depth=3',
            '--number-sections',
            '--css=report_style.css',
            '--standalone'
        ]
        
        print("Generating HTML report...")
        subprocess.run(cmd, check=True)
        print(f"HTML report generated successfully: {output_file}")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"Error generating HTML: {e}")
        return False

def create_css():
    """Create CSS file for HTML report"""
    css_content = """
    body {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        line-height: 1.6;
        max-width: 1000px;
        margin: 0 auto;
        padding: 20px;
        color: #333;
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: #2c3e50;
        margin-top: 2em;
    }
    
    h1 {
        border-bottom: 3px solid #3498db;
        padding-bottom: 10px;
    }
    
    h2 {
        border-bottom: 2px solid #ecf0f1;
        padding-bottom: 5px;
    }
    
    code {
        background-color: #f8f9fa;
        padding: 2px 4px;
        border-radius: 3px;
        font-family: 'Courier New', monospace;
    }
    
    pre {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 5px;
        overflow-x: auto;
        border-left: 4px solid #3498db;
    }
    
    img {
        max-width: 100%;
        height: auto;
        display: block;
        margin: 20px auto;
        border: 1px solid #ddd;
        border-radius: 5px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    
    table {
        border-collapse: collapse;
        width: 100%;
        margin: 20px 0;
    }
    
    th, td {
        border: 1px solid #ddd;
        padding: 12px;
        text-align: left;
    }
    
    th {
        background-color: #3498db;
        color: white;
    }
    
    tr:nth-child(even) {
        background-color: #f2f2f2;
    }
    
    .toc {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 5px;
        margin: 20px 0;
    }
    
    blockquote {
        border-left: 4px solid #3498db;
        margin: 0;
        padding-left: 20px;
        font-style: italic;
        color: #666;
    }
    """
    
    with open('report_style.css', 'w') as f:
        f.write(css_content)

def main():
    """Main function"""
    print("="*50)
    print("PDF REPORT GENERATOR")
    print("="*50)
    
    # Create CSS for HTML version
    create_css()
    
    # Try to generate PDF
    if generate_pdf():
        print("\n✅ PDF report generated successfully!")
    else:
        print("\n❌ PDF generation failed. Trying HTML version...")
        if generate_html():
            print("\n✅ HTML report generated as fallback!")
        else:
            print("\n❌ Both PDF and HTML generation failed.")
            print("You can still view the markdown report: project_report_with_images.md")
    
    print("\nGenerated files:")
    for file in ['SVM_Text_Classification_Report.pdf', 'SVM_Text_Classification_Report.html']:
        if os.path.exists(file):
            print(f"- {file}")

if __name__ == "__main__":
    main()
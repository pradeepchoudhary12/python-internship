"""
Task 2: Automated PDF Report Generation
Author: CodTech Python Intern
Description: Reads student performance data from a CSV, performs data analysis 
             using pandas, creates custom data visualizations using matplotlib, 
             and automatically generates a beautifully formatted, publication-quality 
             PDF report using fpdf2.
"""

import os
import sys
from datetime import datetime

# -------------------------------------------------------------------------
# DEPENDENCY SYSTEM CHECK
# -------------------------------------------------------------------------
# Since this script may run in different environments, we verify that the
# required libraries are present. If not, we instruct the user.
try:
    import pandas as pd
    import matplotlib.pyplot as plt
    from fpdf import FPDF
except ImportError as e:
    missing_lib = str(e).split("name ")[-1].replace("'", "")
    print(f"Error: Required library is missing: {missing_lib}")
    print("Please install required libraries by running:")
    print("pip install pandas matplotlib fpdf2")
    sys.exit(1)

# -------------------------------------------------------------------------
# DESIGN CONSTANTS (Color Palette & Styling)
# -------------------------------------------------------------------------
# We define a consistent, elegant color scheme to give the report a premium feel.
COLOR_PRIMARY = (42, 47, 79)      # Deep Indigo/Navy (#2A2F4F) - Main headers and branding
COLOR_SECONDARY = (26, 147, 111)  # Soft Emerald/Teal (#1A936F) - Pass highlights / secondary headers
COLOR_ACCENT = (235, 94, 85)      # Soft Coral (#EB5E55) - Fail highlights / accent markers
COLOR_BG_LIGHT = (245, 245, 247)  # Light Cool Gray (#F5F5F7) - Table zebra striping & KPI card backgrounds
COLOR_TEXT_DARK = (40, 40, 40)     # Off-Black (#282828) - Body text for high readability
COLOR_TEXT_MUTED = (110, 110, 115) # Muted Gray (#6E6E73) - Footers, dates, captions
COLOR_WHITE = (255, 255, 255)

PASSING_THRESHOLD = 50  # Passing marks out of 100

# -------------------------------------------------------------------------
# CUSTOM PDF CLASS (fpdf2)
# -------------------------------------------------------------------------
class ModernPDF(FPDF):
    """Custom FPDF class to implement modern, branded headers, footers, and page numbers."""
    
    def header(self):
        # We only print the top decorative band if we are NOT on the very first page title block
        # but to keep it simple, we draw a consistent, sleek minimal top header.
        self.set_fill_color(*COLOR_PRIMARY)
        self.rect(0, 0, 210, 8, 'F')  # Top colored thin banner strip
        
        # Subtle running header text
        self.set_y(12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*COLOR_TEXT_MUTED)
        self.cell(0, 5, "CodTech Internship - Academic Performance Analytics", align="R")
        self.ln(8)

    def footer(self):
        # Position footer at 15 mm from bottom
        self.set_y(-15)
        
        # Draw a thin horizontal rule above the footer
        self.set_draw_color(220, 220, 225)
        self.set_line_width(0.3)
        self.line(15, self.get_y(), 195, self.get_y())
        
        # Footer text
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*COLOR_TEXT_MUTED)
        
        # Left side: Date generated
        current_date = datetime.now().strftime("%B %d, %Y")
        self.cell(90, 10, f"Generated: {current_date}", align="L")
        
        # Right side: Page Number (fpdf2 automatically tracks pages and we can use page_no())
        self.cell(90, 10, f"Page {self.page_no()}", align="R")


# -------------------------------------------------------------------------
# CORE LOGIC FUNCTIONS
# -------------------------------------------------------------------------
def load_and_analyze_data(csv_path):
    """
    Reads the student data from CSV, performs comprehensive analysis,
    and returns both the processed DataFrame and a dictionary of key metrics.
    """
    print(f"[*] Reading data from '{csv_path}'...")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Source CSV file '{csv_path}' not found.")
        
    df = pd.read_csv(csv_path)
    
    # Strip any potential leading/trailing whitespaces in column names or string values
    df.columns = df.columns.str.strip()
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.strip()

    print("[*] Performing statistical analysis on marks...")
    # Calculate statistics
    avg_marks = df["Marks"].mean()
    highest_idx = df["Marks"].idxmax()
    lowest_idx = df["Marks"].idxmin()
    
    highest_student = df.loc[highest_idx, "Name"]
    highest_mark = df.loc[highest_idx, "Marks"]
    lowest_student = df.loc[lowest_idx, "Name"]
    lowest_mark = df.loc[lowest_idx, "Marks"]
    
    # Analyze passing status (Pass >= PASSING_THRESHOLD)
    df["Status"] = df["Marks"].apply(lambda x: "Pass" if x >= PASSING_THRESHOLD else "Fail")
    pass_count = (df["Status"] == "Pass").sum()
    fail_count = (df["Status"] == "Fail").sum()
    total_students = len(df)
    pass_percentage = (pass_count / total_students) * 100
    
    metrics = {
        "total_students": total_students,
        "avg_marks": round(avg_marks, 2),
        "highest_student": highest_student,
        "highest_mark": highest_mark,
        "lowest_student": lowest_student,
        "lowest_mark": lowest_mark,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "pass_percentage": round(pass_percentage, 1)
    }
    
    print(f"    - Total Students: {total_students}")
    print(f"    - Class Average: {metrics['avg_marks']:.2f}")
    print(f"    - Highest Score: {highest_mark} ({highest_student})")
    print(f"    - Lowest Score: {lowest_mark} ({lowest_student})")
    print(f"    - Pass Rate: {metrics['pass_percentage']}% ({pass_count} Passed, {fail_count} Failed)")
    
    return df, metrics


def generate_visualization(df, output_img_path):
    """
    Generates a premium, clean horizontal bar chart showing student scores
    relative to the passing threshold, saving it as an image.
    """
    print(f"[*] Creating visualization chart at '{output_img_path}'...")
    
    # Sort data for a clean presentation (highest marks at the top)
    df_sorted = df.sort_values(by="Marks", ascending=True)
    
    # Set up the matplotlib figure with modern aesthetics
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['font.family'] = 'sans-serif'
    
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
    
    # Define colors based on Pass/Fail status
    colors = [
        f"#{COLOR_SECONDARY[0]:02x}{COLOR_SECONDARY[1]:02x}{COLOR_SECONDARY[2]:02x}" if status == "Pass"
        else f"#{COLOR_ACCENT[0]:02x}{COLOR_ACCENT[1]:02x}{COLOR_ACCENT[2]:02x}"
        for status in df_sorted["Status"]
    ]
    
    # Create horizontal bar chart
    bars = ax.barh(df_sorted["Name"], df_sorted["Marks"], color=colors, height=0.6, edgecolor='none')
    
    # Draw an elegant vertical dashed line at the passing threshold
    ax.axvline(x=PASSING_THRESHOLD, color='#7E8A9F', linestyle='--', linewidth=1.2, alpha=0.8)
    ax.text(PASSING_THRESHOLD + 1, -0.4, f'Passing Mark ({PASSING_THRESHOLD})', 
            color='#5E6A7F', fontsize=10, fontstyle='italic', weight='bold')
    
    # Add numerical labels inside/outside the bars
    for bar in bars:
        width = bar.get_width()
        text_color = '#282828'
        # Position slightly to the right of the bar
        ax.text(width + 1.2, bar.get_y() + bar.get_height()/2, f'{width}', 
                va='center', ha='left', fontsize=10, weight='semibold', color=text_color)
        
    # Styling and cleaning up the axes
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_color('#D1D1D6')
    ax.spines['left'].set_linewidth(1)
    
    # Add a soft grid for the X-axis marks
    ax.xaxis.grid(True, linestyle=':', alpha=0.6, color='#D1D1D6')
    ax.set_axisbelow(True)
    
    # Labels & Title
    ax.set_xlabel("Marks Scored (out of 100)", fontsize=11, fontweight='bold', color='#48484A', labelpad=10)
    ax.set_title("Student Marks Analysis (Sorted by Rank)", fontsize=14, fontweight='bold', color='#1C1C1E', pad=18)
    
    # Set visual range
    ax.set_xlim(0, 105)
    
    # Highlight Y axis ticks nicely
    ax.tick_params(axis='y', colors='#282828', labelsize=10)
    ax.tick_params(axis='x', colors='#6E6E73', labelsize=10)
    
    plt.tight_layout()
    plt.savefig(output_img_path, transparent=True)
    plt.close()
    print("    - Visualization successfully saved.")


def compile_pdf_report(df, metrics, chart_path, pdf_output_path):
    """
    Assembles the data, analysis metrics, and chart into a stunning, multipage 
    academic performance report.
    """
    print(f"[*] Assembling and formatting PDF report: '{pdf_output_path}'...")
    
    # 1. Initialize custom PDF layout (A4 portrait, margins: 15mm)
    pdf = ModernPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=20)
    
    # Add the first page
    pdf.add_page()
    
    # ---------------------------------------------------------
    # PAGE 1: TITLE & COVER HEADER
    # ---------------------------------------------------------
    pdf.set_y(22)
    pdf.set_font("Helvetica", "B", 24)
    pdf.set_text_color(*COLOR_PRIMARY)
    pdf.cell(0, 10, "ACADEMIC PERFORMANCE REPORT", align="L")
    pdf.ln(10)
    
    # Subtitle
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*COLOR_SECONDARY)
    pdf.cell(0, 6, "Automated Student Assessment & Analytics Portfolio", align="L")
    pdf.ln(6)
    
    # Decorative line under header
    pdf.ln(4)
    pdf.set_draw_color(*COLOR_PRIMARY)
    pdf.set_line_width(0.8)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(6)
    
    # Metadata Block (2 columns)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*COLOR_TEXT_DARK)
    pdf.cell(100, 5, "Organization: CodTech Applied Systems Academy", align="L")
    current_date = datetime.now().strftime("%B %d, %Y")
    pdf.cell(80, 5, f"Date Generated: {current_date}", align="R")
    pdf.ln(5)
    pdf.cell(100, 5, "Department: Student Evaluation & Statistics Division", align="L")
    pdf.cell(80, 5, "Status: Final Assessment Release", align="R")
    pdf.ln(5)
    
    pdf.ln(10)
    
    # ---------------------------------------------------------
    # SECTION 1: EXECUTIVE SUMMARY (KPI CARDS)
    # ---------------------------------------------------------
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(*COLOR_PRIMARY)
    pdf.cell(0, 8, "1. Executive Summary")
    pdf.ln(8)
    
    # Divider
    pdf.set_draw_color(220, 220, 225)
    pdf.set_line_width(0.4)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(5)
    
    # Brief description
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*COLOR_TEXT_DARK)
    desc_text = (
        "This report provides an automated, data-driven synthesis of student performances. "
        "The analysis encompasses descriptive statistics, failure ratios, and marks distribution "
        "designed to assist educators in identifying high performers and student intervention needs."
    )
    pdf.multi_cell(0, 5, desc_text)
    pdf.ln(6)
    
    # KPI metrics boxes layout (Using cells with fills)
    # We will lay out two rows of callout cards to summarize metrics
    card_w = 54
    card_h = 24
    spacing = 9
    
    # --- Card 1: Total Students ---
    x_start = pdf.get_x()
    y_start = pdf.get_y()
    
    # Background fill
    pdf.set_fill_color(*COLOR_BG_LIGHT)
    pdf.rect(x_start, y_start, card_w, card_h, 'F')
    # Draw left border accent in Primary Color
    pdf.set_draw_color(*COLOR_PRIMARY)
    pdf.set_line_width(1.5)
    pdf.line(x_start, y_start, x_start, y_start + card_h)
    
    pdf.set_xy(x_start + 4, y_start + 4)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*COLOR_TEXT_MUTED)
    pdf.cell(card_w - 8, 4, "TOTAL STUDENTS")
    pdf.ln(4)
    pdf.set_x(x_start + 4)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(*COLOR_PRIMARY)
    pdf.cell(card_w - 8, 10, f"{metrics['total_students']}")
    
    # --- Card 2: Class Average ---
    x_card2 = x_start + card_w + spacing
    pdf.set_fill_color(*COLOR_BG_LIGHT)
    pdf.rect(x_card2, y_start, card_w, card_h, 'F')
    pdf.set_draw_color(*COLOR_SECONDARY)
    pdf.line(x_card2, y_start, x_card2, y_start + card_h)
    
    pdf.set_xy(x_card2 + 4, y_start + 4)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*COLOR_TEXT_MUTED)
    pdf.cell(card_w - 8, 4, "CLASS AVERAGE")
    pdf.ln(4)
    pdf.set_x(x_card2 + 4)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(*COLOR_SECONDARY)
    pdf.cell(card_w - 8, 10, f"{metrics['avg_marks']}%")
    
    # --- Card 3: Pass Rate ---
    x_card3 = x_card2 + card_w + spacing
    pdf.set_fill_color(*COLOR_BG_LIGHT)
    pdf.rect(x_card3, y_start, card_w, card_h, 'F')
    # Use Emerald if rate is >= 75%, otherwise coral
    border_col = COLOR_SECONDARY if metrics['pass_percentage'] >= 75 else COLOR_ACCENT
    pdf.set_draw_color(*border_col)
    pdf.line(x_card3, y_start, x_card3, y_start + card_h)
    
    pdf.set_xy(x_card3 + 4, y_start + 4)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*COLOR_TEXT_MUTED)
    pdf.cell(card_w - 8, 4, "PASS RATE")
    pdf.ln(4)
    pdf.set_x(x_card3 + 4)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(*border_col)
    pdf.cell(card_w - 8, 10, f"{metrics['pass_percentage']}%")
    
    pdf.ln(card_h + 8)  # Reset positioning below cards
    
    # ---------------------------------------------------------
    # SECTION 2: SUMMARY STATISTICS TABLE
    # ---------------------------------------------------------
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*COLOR_PRIMARY)
    pdf.cell(0, 6, "Core Statistical Indicators")
    pdf.ln(6)
    pdf.ln(2)
    
    # Constructing a structured metric table
    table_x = pdf.get_x()
    
    # Table headers
    pdf.set_fill_color(*COLOR_PRIMARY)
    pdf.set_text_color(*COLOR_WHITE)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(85, 8, " Key Indicator Metric", fill=True)
    pdf.cell(95, 8, " Analysis Value / Student Reference", fill=True)
    pdf.ln(8)
    
    # Table rows
    rows = [
        ("Highest Score Achieved", f"{metrics['highest_mark']} marks ({metrics['highest_student']})"),
        ("Lowest Score Achieved", f"{metrics['lowest_mark']} marks ({metrics['lowest_student']})"),
        ("Passing Students", f"{metrics['pass_count']} students"),
        ("Failing Students (Needs Intervention)", f"{metrics['fail_count']} students")
    ]
    
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*COLOR_TEXT_DARK)
    for i, (label, val) in enumerate(rows):
        # Zebra striping
        fill = (i % 2 == 1)
        pdf.set_fill_color(*COLOR_BG_LIGHT) if fill else pdf.set_fill_color(*COLOR_WHITE)
        
        pdf.cell(85, 8, f"  {label}", fill=True)
        # Highlight Failing Students in Accent color
        if "Failing" in label:
            pdf.set_text_color(*COLOR_ACCENT)
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(95, 8, f"  {val}", fill=True)
            pdf.ln(8)
            pdf.set_text_color(*COLOR_TEXT_DARK)
            pdf.set_font("Helvetica", "", 10)
        else:
            pdf.cell(95, 8, f"  {val}", fill=True)
            pdf.ln(8)
            
    pdf.ln(12)
    
    # ---------------------------------------------------------
    # SECTION 3: DETAILED RECORD LISTING
    # ---------------------------------------------------------
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(*COLOR_PRIMARY)
    pdf.cell(0, 8, "2. Individual Student Records")
    pdf.ln(8)
    
    # Divider
    pdf.set_draw_color(220, 220, 225)
    pdf.set_line_width(0.4)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(4)
    
    # Table column widths
    c_width_name = 60
    c_width_sub = 40
    c_width_marks = 25
    c_width_grade = 25
    c_width_stat = 30
    
    # Header
    pdf.set_fill_color(*COLOR_PRIMARY)
    pdf.set_text_color(*COLOR_WHITE)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(c_width_name, 8, " Student Name", fill=True)
    pdf.cell(c_width_sub, 8, " Subject", fill=True)
    pdf.cell(c_width_marks, 8, " Marks", fill=True, align="C")
    pdf.cell(c_width_grade, 8, " Grade", fill=True, align="C")
    pdf.cell(c_width_stat, 8, " Status", fill=True, align="C")
    pdf.ln(8)
    
    # Student records rows
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(*COLOR_TEXT_DARK)
    for idx, row in df.iterrows():
        fill = (idx % 2 == 1)
        pdf.set_fill_color(*COLOR_BG_LIGHT) if fill else pdf.set_fill_color(*COLOR_WHITE)
        
        pdf.cell(c_width_name, 7, f"  {row['Name']}", fill=True)
        pdf.cell(c_width_sub, 7, f"  {row['Subject']}", fill=True)
        pdf.cell(c_width_marks, 7, f"{row['Marks']}", fill=True, align="C")
        pdf.cell(c_width_grade, 7, f"{row['Grade']}", fill=True, align="C")
        
        # Color status column based on Pass/Fail
        if row["Status"] == "Pass":
            pdf.set_text_color(*COLOR_SECONDARY)
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.cell(c_width_stat, 7, "Pass", fill=True, align="C")
            pdf.ln(7)
        else:
            pdf.set_text_color(*COLOR_ACCENT)
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.cell(c_width_stat, 7, "Fail", fill=True, align="C")
            pdf.ln(7)
            
        # Restore basic styling
        pdf.set_text_color(*COLOR_TEXT_DARK)
        pdf.set_font("Helvetica", "", 9.5)
        
    # ---------------------------------------------------------
    # PAGE 2: VISUAL ANALYTICS & INSIGHTS
    # ---------------------------------------------------------
    pdf.add_page()
    
    pdf.set_y(22)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(*COLOR_PRIMARY)
    pdf.cell(0, 8, "3. Visual Performance Insights")
    pdf.ln(8)
    
    # Divider
    pdf.set_draw_color(220, 220, 225)
    pdf.set_line_width(0.4)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(6)
    
    # Embed the saved matplotlib chart
    # Total A4 width: 210mm. Left margin: 15mm. Max content width = 180mm
    chart_y = pdf.get_y()
    pdf.image(chart_path, x=15, y=chart_y, w=180)
    pdf.ln(120)  # Move cursor below the chart image (matplotlib image is roughly 110-120mm height at w=180)
    
    # Section: Key Conclusions & Recommendations
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*COLOR_PRIMARY)
    pdf.cell(0, 6, "Observations and Academic Strategy")
    pdf.ln(6)
    pdf.ln(2)
    
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*COLOR_TEXT_DARK)
    
    # Dynamically compile recommendations based on metrics
    rec_text = (
        f"1. Overall Score Distribution: The cohort achieves a passing rate of {metrics['pass_percentage']}%, "
        f"with a average performance of {metrics['avg_marks']} marks. Highly exceptional performance is observed in "
        f"individual students like {metrics['highest_student']} who scored the maximum grade ({metrics['highest_mark']} marks).\n\n"
        f"2. Focused Interventions: There are {metrics['fail_count']} student(s) currently marked under failing status (below {PASSING_THRESHOLD} marks). "
        f"Namely, {metrics['lowest_student']} scored the lowest ({metrics['lowest_mark']} marks). We recommend coordinating target remedial sessions "
        "to assist students who have fallen behind current proficiency standards.\n\n"
        "3. Curricular Integrity: The subjects of Mathematics and Science demonstrate standard grade variance. "
        "Continued formative assessment cycles should be sustained to identify individual skill gaps early in the semester."
    )
    pdf.multi_cell(0, 5, rec_text)
    
    # Sign-off block
    pdf.ln(10)
    pdf.set_draw_color(200, 200, 200)
    pdf.set_line_width(0.2)
    pdf.line(15, pdf.get_y(), 75, pdf.get_y())
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(*COLOR_PRIMARY)
    pdf.cell(60, 4, "Signature: Office of the Academic Registrar")
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(*COLOR_TEXT_MUTED)
    pdf.cell(60, 4, "CodTech Education & Evaluation Services")
    
    # Save the PDF report
    pdf.output(pdf_output_path)
    print("    - PDF successfully generated and saved.")


# -------------------------------------------------------------------------
# MAIN EXECUTION
# -------------------------------------------------------------------------
if __name__ == "__main__":
    print("="*60)
    print("        CODTECH AUTOMATED PDF REPORT GENERATOR INITIALIZED")
    print("="*60)
    
    # File Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_file = os.path.join(base_dir, "students_data.csv")
    temp_chart = os.path.join(base_dir, "marks_chart.png")
    output_pdf = os.path.join(base_dir, "academic_report.pdf")
    
    try:
        # Step 1: Read and analyze students CSV data
        df, metrics = load_and_analyze_data(csv_file)
        print("-" * 60)
        
        # Step 2: Generate data visualization bar chart image
        generate_visualization(df, temp_chart)
        print("-" * 60)
        
        # Step 3: Build and save the publication-quality PDF report
        compile_pdf_report(df, metrics, temp_chart, output_pdf)
        print("-" * 60)
        
        # Step 4: Cleanup temporary visual assets
        if os.path.exists(temp_chart):
            print("[*] Cleaning up temporary image files...")
            os.remove(temp_chart)
            print("    - Temporary asset removed successfully.")
            
        print("=" * 60)
        print(" SUCCESS: Automated PDF Report generation complete.")
        print(f" Output Location: {output_pdf}")
        print("=" * 60)
        
    except Exception as err:
        print(f"\n[FATAL ERROR] An unexpected error occurred: {err}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

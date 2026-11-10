"""
Utility functions for MDFSMOVRP solver.

This module provides helper functions for logging, file management,
and result tracking.

Author: Mahdi Khemakhem
Date: October 31, 2025
License: Free to use for personal or commercial projects.
"""

import os
import time
from datetime import datetime
from typing import Optional, Dict, Any
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows


class Logger:
    """Simple logger for console output with timestamps."""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
    
    def info(self, message: str):
        """Log an info message."""
        if self.verbose:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] INFO: {message}")
    
    def success(self, message: str):
        """Log a success message."""
        if self.verbose:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] ✅ SUCCESS: {message}")
    
    def warning(self, message: str):
        """Log a warning message."""
        if self.verbose:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] ⚠️  WARNING: {message}")
    
    def error(self, message: str):
        """Log an error message."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] ❌ ERROR: {message}")
    
    def separator(self, char: str = "=", length: int = 80):
        """Print a separator line."""
        if self.verbose:
            print(char * length)


def create_result_directory(base_path: str, model_name: str, timestamp: bool = True) -> str:
    """
    Create a directory for storing results.
    
    Args:
        base_path: Base path for results
        model_name: Name of the model (e.g., "model4", "model5")
        timestamp: Whether to include timestamp in directory name
    
    Returns:
        Path to the created directory
    """
    if timestamp:
        time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        dir_name = f"{model_name}_results_{time_str}"
    else:
        dir_name = f"{model_name}_results"
    
    result_path = os.path.join(base_path, dir_name)
    os.makedirs(result_path, exist_ok=True)
    
    # Create subdirectories
    os.makedirs(os.path.join(result_path, "plots"), exist_ok=True)
    os.makedirs(os.path.join(result_path, "solutions"), exist_ok=True)
    os.makedirs(os.path.join(result_path, "lp_files"), exist_ok=True)
    
    return result_path


def save_summary_to_excel(results_data: list, output_path: str, model_name: str):
    """
    Save summary results to an Excel file with professional formatting.
    Updates progressively - appends to existing file or creates new one.
    
    Args:
        results_data: List of dictionaries containing result data
        output_path: Path to save the Excel file
        model_name: Name of the model
    """
    if not results_data:
        return
    
    # Create DataFrame
    df = pd.DataFrame(results_data)
    
    # Define column order
    columns = [
        'Instance', 'Original_Name', 'Customers', 'Depots', 'Vehicle_Types',
        'Status', 'Objective_Value', 'Best_Bound', 'Gap_%', 
        'Num_Routes', 'Total_Distance', 'CPU_Time_s'
    ]
    
    # Reorder columns (only include existing columns)
    df = df[[col for col in columns if col in df.columns]]
    
    # Create Excel writer
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Results', index=False)
        
        # Get workbook and worksheet
        workbook = writer.book
        worksheet = writer.sheets['Results']
        
        # Style header row - Blue
        header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=11)
        header_alignment = Alignment(horizontal="center", vertical="center")
        
        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_alignment
        
        # Style data cells with alternating colors
        data_alignment = Alignment(horizontal="center", vertical="center")
        thin_border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        # Alternate row colors
        light_fill = PatternFill(start_color="E7E6E6", end_color="E7E6E6", fill_type="solid")
        white_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
        
        for idx, row in enumerate(worksheet.iter_rows(min_row=2, max_row=worksheet.max_row), start=2):
            fill = light_fill if idx % 2 == 0 else white_fill
            for cell in row:
                cell.alignment = data_alignment
                cell.border = thin_border
                cell.fill = fill
                
                # Color code status
                if cell.column == 6:  # Status column
                    if cell.value == 'OPTIMAL':
                        cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                        cell.font = Font(color="006100", bold=True)
                    elif cell.value == 'TIME_LIMIT':
                        cell.fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
                        cell.font = Font(color="9C6500")
                    elif cell.value in ['INFEASIBLE', 'NUMERIC']:
                        cell.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
                        cell.font = Font(color="9C0006")
        
        # Auto-adjust column widths
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            worksheet.column_dimensions[column_letter].width = adjusted_width
        
        # Add metadata sheet
        metadata = pd.DataFrame({
            'Property': ['Model', 'Last Updated', 'Total Instances', 'Solved Optimally'],
            'Value': [
                model_name,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                len(df),
                len(df[df['Status'] == 'OPTIMAL']) if 'Status' in df.columns else 0
            ]
        })
        metadata.to_excel(writer, sheet_name='Info', index=False)
        
        # Style metadata sheet
        meta_sheet = writer.sheets['Info']
        for cell in meta_sheet[1]:
            cell.fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(horizontal="center", vertical="center")


def save_comparison_excel(results_m4: list, results_m5: list, output_path: str):
    """
    Save comparison between Model 4 and Model 5 with beautiful formatting.
    Updates progressively.
    
    Args:
        results_m4: Results from Model 4
        results_m5: Results from Model 5
        output_path: Path to save comparison Excel
    """
    if not results_m4 and not results_m5:
        return
    
    # Create DataFrames
    df_m4 = pd.DataFrame(results_m4) if results_m4 else pd.DataFrame()
    df_m5 = pd.DataFrame(results_m5) if results_m5 else pd.DataFrame()
    
    # Initialize comparison as None (will be created if both dataframes exist)
    comparison = None
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # Create comparison sheet
        if not df_m4.empty and not df_m5.empty:
            # Merge on instance
            comparison = pd.merge(
                df_m4[['Instance', 'Objective_Value', 'CPU_Time_s', 'Status']],
                df_m5[['Instance', 'Objective_Value', 'CPU_Time_s', 'Status']],
                on='Instance',
                suffixes=('_M4', '_M5'),
                how='outer'
            )
            
            # Calculate differences
            comparison['Obj_Diff'] = comparison['Objective_Value_M5'] - comparison['Objective_Value_M4']
            comparison['Obj_Diff_%'] = (comparison['Obj_Diff'] / comparison['Objective_Value_M4'] * 100).round(2)
            comparison['Time_Diff'] = comparison['CPU_Time_s_M5'] - comparison['CPU_Time_s_M4']
            comparison['Winner'] = comparison.apply(
                lambda row: 'M4' if row['Objective_Value_M4'] < row['Objective_Value_M5'] 
                else ('M5' if row['Objective_Value_M5'] < row['Objective_Value_M4'] else 'Tie'),
                axis=1
            )
            
            comparison.to_excel(writer, sheet_name='Comparison', index=False)
            
            # Style comparison sheet
            ws = writer.sheets['Comparison']
            
            # Header styling - Purple
            header_fill = PatternFill(start_color="7030A0", end_color="7030A0", fill_type="solid")
            header_font = Font(color="FFFFFF", bold=True, size=11)
            
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            
            # Data styling
            for idx, row in enumerate(ws.iter_rows(min_row=2, max_row=ws.max_row), start=2):
                for cell in row:
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    cell.border = Border(
                        left=Side(style='thin'),
                        right=Side(style='thin'),
                        top=Side(style='thin'),
                        bottom=Side(style='thin')
                    )
                    
                    # Color winner column
                    if cell.column == ws.max_column:  # Winner column
                        if cell.value == 'M4':
                            cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                            cell.font = Font(color="006100", bold=True)
                        elif cell.value == 'M5':
                            cell.fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
                            cell.font = Font(color="9C6500", bold=True)
            
            # Auto-adjust columns
            for column in ws.columns:
                max_length = max(len(str(cell.value or '')) for cell in column)
                ws.column_dimensions[column[0].column_letter].width = min(max_length + 2, 50)
        
        # Add Model 4 detailed results
        if not df_m4.empty:
            df_m4.to_excel(writer, sheet_name='Model4_Details', index=False)
            ws = writer.sheets['Model4_Details']
            for cell in ws[1]:
                cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
                cell.font = Font(color="FFFFFF", bold=True)
                cell.alignment = Alignment(horizontal="center", vertical="center")
        
        # Add Model 5 detailed results
        if not df_m5.empty:
            df_m5.to_excel(writer, sheet_name='Model5_Details', index=False)
            ws = writer.sheets['Model5_Details']
            for cell in ws[1]:
                cell.fill = PatternFill(start_color="ED7D31", end_color="ED7D31", fill_type="solid")
                cell.font = Font(color="FFFFFF", bold=True)
                cell.alignment = Alignment(horizontal="center", vertical="center")
        
        # Summary statistics
        summary_data = {
            'Metric': ['Total Instances', 'M4 Optimal', 'M5 Optimal', 'M4 Avg Time', 'M5 Avg Time'],
            'Value': [
                len(comparison) if (comparison is not None and not comparison.empty) else 0,
                len(df_m4[df_m4['Status'] == 'OPTIMAL']) if not df_m4.empty else 0,
                len(df_m5[df_m5['Status'] == 'OPTIMAL']) if not df_m5.empty else 0,
                df_m4['CPU_Time_s'].mean() if not df_m4.empty else 0,
                df_m5['CPU_Time_s'].mean() if not df_m5.empty else 0
            ]
        }
        pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
        
        ws = writer.sheets['Summary']
        for cell in ws[1]:
            cell.fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(horizontal="center", vertical="center")


def save_detailed_gurobi_log(gurobi_logs: list, output_path: str):
    """
    Save detailed Gurobi solver logs to Excel file.
    
    Args:
        gurobi_logs: List of dictionaries containing Gurobi iteration logs
        output_path: Path to save the Excel file
    """
    if not gurobi_logs:
        return
    
    df = pd.DataFrame(gurobi_logs)
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Gurobi_Log', index=False)
        
        # Format header
        workbook = writer.book
        worksheet = writer.sheets['Gurobi_Log']
        
        header_fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        
        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        
        # Auto-adjust column widths
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 30)
            worksheet.column_dimensions[column_letter].width = adjusted_width


def format_time(seconds: float) -> str:
    """
    Format time in seconds to a human-readable string.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.2f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.2f}s"


def format_gap(gap: float) -> str:
    """
    Format MIP gap as percentage string.
    
    Args:
        gap: MIP gap as decimal (e.g., 0.05 for 5%)
    
    Returns:
        Formatted gap string (e.g., "5.00%")
    """
    return f"{gap * 100:.2f}%"


class ResultTracker:
    """Track and store results for each instance solved."""
    
    def __init__(self):
        self.results = []
        self.gurobi_logs = []
    
    def add_result(self, result_dict: Dict[str, Any]):
        """Add a result dictionary to the tracker."""
        self.results.append(result_dict)
    
    def add_gurobi_log(self, log_dict: Dict[str, Any]):
        """Add a Gurobi log entry to the tracker."""
        self.gurobi_logs.append(log_dict)
    
    def get_results(self) -> list:
        """Get all stored results."""
        return self.results
    
    def get_gurobi_logs(self) -> list:
        """Get all Gurobi logs."""
        return self.gurobi_logs
    
    def clear(self):
        """Clear all stored results and logs."""
        self.results.clear()
        self.gurobi_logs.clear()

"""
Task 1: Weather API Integration and Data Visualization Dashboard
City: Jaipur, India

This script demonstrates API integration, JSON parsing, data manipulation with pandas,
and professional data visualization using matplotlib and seaborn.

Features:
- Robust fetching of 5-day/3-hour weather forecast data from OpenWeatherMap API.
- Data processing and modeling using Pandas DataFrames.
- A high-resolution, professional 4-chart visualization dashboard saved to disk.
"""

import os
import sys
import random
import requests
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime

# Configure Matplotlib to use the 'Agg' backend.
# This prevents GUI window popups and allows the script to run seamlessly
# in all environments (headless servers, automated runners, docker, etc.).
matplotlib.use('Agg')

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CITY = "Jaipur"
# Your 32-character OpenWeatherMap API Key
API_KEY = "c0caf0d8da48957472e0f3c4c6e47c24"

# ==============================================================================
# DATA INTEGRATION & FETCHING
# ==============================================================================

def fetch_weather_forecast(city, api_key):
    """
    Fetches the 5-day / 3-hour weather forecast from the OpenWeatherMap API.
    
    Parameters:
        city (str): The name of the city to get the forecast for.
        api_key (str): Your OpenWeatherMap API Key.
        
    Returns:
        dict: The parsed JSON weather forecast data.
        
    Raises:
        ValueError: If the API key is unconfigured or invalid.
        requests.exceptions.RequestException: For network and HTTP errors.
    """
    # Check if the user hasn't replaced the placeholder key
    if not api_key or api_key == "YOUR_API_KEY_HERE" or len(api_key.strip()) != 32:
        raise ValueError("API Key is unconfigured or in an invalid format.")
        
    # OpenWeatherMap 5-Day Forecast API URL
    url = "https://api.openweathermap.org/data/2.5/forecast"
    params = {
        "q": city,
        "appid": api_key,
        "units": "metric" # Fetch temperatures in Celsius
    }
    
    print(f"[*] Attempting to fetch live forecast data for '{city}' from OpenWeatherMap API...")
    response = requests.get(url, params=params, timeout=10)
    
    # Handle specific API key errors
    if response.status_code == 401:
        raise ValueError(
            "Invalid API key. Please check your OpenWeatherMap account settings. "
            "Note: If you just registered this key, it can take 10 to 30 minutes to activate on OpenWeatherMap's servers."
        )
    elif response.status_code == 404:
        raise ValueError(f"City '{city}' not found in OpenWeatherMap registry.")
        
    response.raise_for_status() # Raise errors for other bad HTTP statuses (e.g. 500)
    return response.json()

# ==============================================================================
# DATA PARSING & MODELING
# ==============================================================================

def parse_weather_json_to_df(weather_json):
    """
    Parses OpenWeatherMap API raw JSON into a clean, structured pandas DataFrame.
    """
    records = []
    
    # Iterate through the forecast list (40 intervals of 3 hours)
    for item in weather_json["list"]:
        record = {
            "datetime": pd.to_datetime(item["dt_txt"]),
            "temp": item["main"]["temp"],
            "feels_like": item["main"]["feels_like"],
            "humidity": item["main"]["humidity"],
            "wind_speed": item["wind"]["speed"],
            "condition": item["weather"][0]["main"],
            "description": item["weather"][0]["description"].title()
        }
        records.append(record)
        
    df = pd.DataFrame(records)
    
    # Sort by datetime to ensure correct visual ordering
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    return df

# ==============================================================================
# DATA VISUALIZATION DASHBOARD
# ==============================================================================

def create_weather_dashboard(df, city, output_filename="weather_dashboard.png"):
    """
    Generates a premium 4-chart matplotlib/seaborn visualization dashboard
    representing the 5-day weather forecast.
    """
    print("[*] Designing dashboard and plotting charts...")
    
    # Set sophisticated theme and styling parameters
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8
    })
    
    # Define a high-quality cohesive color palette
    temp_color = "#E76F51"       # Terracotta/coral orange for actual temperature
    feels_like_color = "#F4A261"  # Soft orange for feels-like temperature
    humidity_colormap = "YlGnBu" # Gradient colormap for humidity
    wind_color = "#2A9D8F"       # Ocean green/teal for wind
    pie_colors = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"] # Custom modern palette
    
    # Initialize a 2x2 multi-panel layout figure (16 inches wide, 12 inches high)
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(16, 12), dpi=150)
    
    # Flatten axes array for simple indexing
    ax1, ax2, ax3, ax4 = axes.flatten()
    
    # --------------------------------------------------------------------------
    # CHART 1: Temperature Line Chart (temp + feels_like)
    # --------------------------------------------------------------------------
    ax1.plot(df["datetime"], df["temp"], color=temp_color, linewidth=2.5, marker="o", markersize=4, label="Actual Temp (°C)")
    ax1.plot(df["datetime"], df["feels_like"], color=feels_like_color, linewidth=1.5, linestyle="--", marker="x", markersize=4, label="Feels Like (°C)")
    
    # Fill region between lines to highlight the difference elegantly
    ax1.fill_between(df["datetime"], df["temp"], df["feels_like"], color=temp_color, alpha=0.15)
    
    ax1.set_title("1. Temperature Trends & Thermal Sensation", pad=12, fontweight="bold")
    ax1.set_ylabel("Temperature (°C)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none")
    
    # Format dates beautifully on X-Axis
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=1)) # Show tick marks daily
    
    # --------------------------------------------------------------------------
    # CHART 2: Humidity Levels (Bar Chart with dynamic gradient)
    # --------------------------------------------------------------------------
    # To keep the bar chart clean and legible, we aggregate the 3-hour data into daily averages
    df_daily = df.copy()
    df_daily["day"] = df_daily["datetime"].dt.strftime("%d %b (%a)")
    df_daily_humidity = df_daily.groupby("day")["humidity"].mean().reset_index()
    
    # Generate a beautiful sequential blue-to-green gradient based on humidity height
    norm = plt.Normalize(df_daily_humidity["humidity"].min() - 5, df_daily_humidity["humidity"].max() + 5)
    colors = matplotlib.colormaps[humidity_colormap](norm(df_daily_humidity["humidity"].values))
    
    bars = ax2.bar(df_daily_humidity["day"], df_daily_humidity["humidity"], color=colors, width=0.55, edgecolor="#555555", linewidth=0.5)
    
    # Add actual value labels on top of each bar
    for bar in bars:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{int(yval)}%", ha="center", va="bottom", fontweight="semibold", color="#333333")
        
    ax2.set_title("2. Average Daily Humidity Levels", pad=12, fontweight="bold")
    ax2.set_ylabel("Relative Humidity (%)")
    ax2.set_ylim(0, 105) # Keep headroom for text annotations
    
    # --------------------------------------------------------------------------
    # CHART 3: Wind Speed Profile (Area Chart)
    # --------------------------------------------------------------------------
    ax3.plot(df["datetime"], df["wind_speed"], color=wind_color, linewidth=2, label="Wind Speed")
    ax3.fill_between(df["datetime"], df["wind_speed"], color=wind_color, alpha=0.25)
    
    ax3.set_title("3. Wind Speed Profile & Convection Trend", pad=12, fontweight="bold")
    ax3.set_xlabel("Forecast Timeline")
    ax3.set_ylabel("Wind Speed (m/s)")
    
    # Format dates beautifully on X-Axis
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax3.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    
    # --------------------------------------------------------------------------
    # CHART 4: Weather Conditions Distribution (Pie Chart)
    # --------------------------------------------------------------------------
    condition_counts = df["condition"].value_counts()
    
    # Slight displacement ('explode') for all slices to create a sleek modern 3D ring feel
    explode = [0.03] * len(condition_counts)
    
    ax4.pie(
        condition_counts,
        labels=condition_counts.index,
        autopct='%1.1f%%',
        startangle=140,
        colors=pie_colors[:len(condition_counts)],
        explode=explode,
        shadow=False,
        textprops={'fontweight': 'bold', 'color': '#222222'}
    )
    
    # Draw a thin white circle at the center to transform it into a gorgeous donut chart
    centre_circle = plt.Circle((0,0), 0.70, fc='white', edgecolor="#EAEAEA")
    ax4.add_artist(centre_circle)
    
    ax4.set_title("4. Distribution of Weather Conditions", pad=12, fontweight="bold")
    
    # --------------------------------------------------------------------------
    # GLOBAL DASHBOARD STYLING & EXPORTS
    # --------------------------------------------------------------------------
    # Construct descriptive Title Banner
    banner_text = f"5-DAY WEATHER FORECAST DASHBOARD: {city.upper()}, INDIA"
    
    # Calculate some descriptive KPIs to place in the banner subtitle
    max_temp = df["temp"].max()
    min_temp = df["temp"].min()
    avg_humidity = df["humidity"].mean()
    
    subtitle_text = (
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}   |   "
        f"Max Temperature: {max_temp}°C   |   "
        f"Min Temperature: {min_temp}°C   |   "
        f"Avg Relative Humidity: {avg_humidity:.1f}%"
    )
    
    # Create Title and Subtitle as overall figure text
    fig.suptitle(banner_text, fontsize=18, fontweight="bold", color="#1D3557", y=0.96)
    fig.text(0.5, 0.92, subtitle_text, fontsize=11, ha="center", style="italic", color="#4A5568")
    
    # Adjust spacing dynamically to prevent text and subplots overlapping
    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.90])
    
    # Save the output visualization image
    plt.savefig(output_filename, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"[+] Success! Dashboard successfully saved to: '{os.path.abspath(output_filename)}'")

# ==============================================================================
# MAIN APPLICATION CONTROLLER
# ==============================================================================

def main():
    print("=" * 70)
    print("        WEATHER API INTEGRATION & DATA VISUALIZATION DASHBOARD")
    print("=" * 70)
    
    # Fetch live data from API
    try:
        weather_json = fetch_weather_forecast(CITY, API_KEY)
    except Exception as e:
        print(f"\n[FATAL ERROR] Live API connection failed: {e}")
        sys.exit(1)
        
    # Process raw JSON structure into a Pandas DataFrame
    try:
        print("\n[*] Processing and modeling data into a pandas DataFrame...")
        weather_df = parse_weather_json_to_df(weather_json)
        
        # Display a quick preview of the DataFrame to the console
        print("\n--- DATAFRAME QUICK VIEW (First 5 Rows) ---")
        print(weather_df.head().to_string(index=False))
        print("-------------------------------------------\n")
        
        # Render the matplotlib/seaborn visualization dashboard
        output_image = "weather_dashboard.png"
        create_weather_dashboard(weather_df, CITY, output_image)
        
        print("\n" + "=" * 70)
        print(" TASK 1 COMPLETED SUCCESSFULLY USING LIVE API DATA!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n[FATAL ERROR] Could not complete data modeling or visualization: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

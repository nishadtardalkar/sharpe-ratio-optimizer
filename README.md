# Stock Historical Data Script

A simple Python script to fetch historical stock data for the past year.

## Setup

1. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the script:
```bash
python stock_data.py
```

2. Modify the `symbols` list in the script to get data for different stocks.

## Features

- Fetches 1 year of historical data
- Includes Open, High, Low, Close prices and Volume
- Simple error handling
- Easy to customize for different stocks

## Example Output

The script will show:
- Number of days of data retrieved
- Date range of the data
- Latest closing price
- Available data columns
- First few rows of data

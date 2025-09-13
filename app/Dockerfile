# Use official Python image
FROM python:3.13-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose port for Dash app (default 8050)
EXPOSE 8050

# Run the notebook as a script OR start Dash app
# Option 1: Run as Jupyter Notebook server
# CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--allow-root"]

# Option 2: Run your app.py (preferred if you have Dash/Flask app)
CMD ["python", "app.py"]

# Setting Up GitHub for Your Project

This guide will help you save your code to GitHub.

## Step 1: Install Git (if not already installed)

### Option A: Using winget (Windows Package Manager)
```powershell
winget install --id Git.Git -e --source winget
```

### Option B: Download from website
1. Go to https://git-scm.com/download/win
2. Download and run the installer
3. Use default settings (recommended)
4. Restart your terminal/PowerShell after installation

### Option C: Using GitHub Desktop (Easier GUI option)
1. Go to https://desktop.github.com/
2. Download and install GitHub Desktop
3. Sign in with your GitHub account
4. Use the GUI to create and push repositories

## Step 2: Verify Git Installation

After installing, restart PowerShell and run:
```powershell
git --version
```

## Step 3: Configure Git (First Time Only)

```powershell
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

## Step 4: Initialize Repository

```powershell
# Navigate to your project directory
cd "C:\Users\brady\OneDrive\Desktop\School Stuff\SLU SOM\M4\AI radiology"

# Initialize git repository
git init

# Check status
git status
```

## Step 5: Create .gitignore (Already exists!)

Your `.gitignore` file is already set up to exclude:
- Virtual environments (`.venv/`)
- Model checkpoints (`.pth`, `.pt`)
- Data files (large datasets)
- Outputs and logs
- Wandb files

## Step 6: Stage and Commit Files

```powershell
# Add all files (respects .gitignore)
git add .

# Create initial commit
git commit -m "Initial commit: RSNA Pneumonia Detection Challenge setup"
```

## Step 7: Create GitHub Repository

1. Go to https://github.com/new
2. Repository name: `rsna-pneumonia-detection` (or your preferred name)
3. Description: "RSNA Pneumonia Detection Challenge - Object Detection Model"
4. Choose **Private** (recommended for competition code)
5. **DO NOT** initialize with README, .gitignore, or license (we already have these)
6. Click "Create repository"

## Step 8: Connect and Push to GitHub

After creating the repository, GitHub will show you commands. Use these:

```powershell
# Add remote repository (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/rsna-pneumonia-detection.git

# Rename default branch to main (if needed)
git branch -M main

# Push to GitHub
git push -u origin main
```

You'll be prompted for your GitHub username and password (or personal access token).

## Step 9: Set Up Personal Access Token (if needed)

If GitHub asks for a password, you need a Personal Access Token:

1. Go to https://github.com/settings/tokens
2. Click "Generate new token" → "Generate new token (classic)"
3. Name it: "RSNA Project"
4. Select scopes: `repo` (full control of private repositories)
5. Click "Generate token"
6. **Copy the token immediately** (you won't see it again!)
7. Use this token as your password when pushing

## Quick Reference Commands

```powershell
# Check status
git status

# Add all changes
git add .

# Commit changes
git commit -m "Description of changes"

# Push to GitHub
git push

# Pull latest changes
git pull
```

## What Gets Committed

✅ **Will be committed:**
- All Python scripts (`scripts/`, `src/`)
- Configuration files (`configs/`)
- Documentation (`.md` files)
- Requirements (`requirements.txt`)
- Notebooks (`notebooks/`)

❌ **Will NOT be committed** (thanks to .gitignore):
- Virtual environment (`.venv/`)
- Model checkpoints (`.pth` files)
- Large data files
- Training outputs
- Wandb logs

## Troubleshooting

### "Git is not recognized"
- Restart PowerShell after installing Git
- Or use full path: `"C:\Program Files\Git\bin\git.exe"`

### "Authentication failed"
- Use Personal Access Token instead of password
- Or use GitHub Desktop for easier authentication

### "Large file" errors
- Make sure `.gitignore` is working
- Check that data files are excluded
- Use Git LFS for large files if needed


# GitHub Setup Guide

Follow these steps to upload your project to GitHub:

## Step 1: Create a GitHub Repository

1. Go to [GitHub](https://github.com) and sign in
2. Click the "+" icon in the top right corner
3. Select "New repository"
4. Fill in the repository details:
   - **Repository name**: `model-mmlu-flippoint` (or your preferred name)
   - **Description**: "MMLU evaluation framework with top-k and top-p sampling"
   - **Visibility**: Choose Public or Private
   - **DO NOT** initialize with README, .gitignore, or license (we already have these)
5. Click "Create repository"

## Step 2: Initialize Git and Push to GitHub

Run these commands in your project directory:

```bash
# Navigate to project directory
cd /home/cyh03223/projects/aip-creager/cyh03223/model-mmlu-flippoint

# Initialize git repository
git init

# Add all files
git add .

# Create initial commit
git commit -m "Initial commit: MMLU evaluation framework with top-k and top-p sampling"

# Add remote repository (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/model-mmlu-flippoint.git

# Rename branch to main (if needed)
git branch -M main

# Push to GitHub
git push -u origin main
```

## Step 3: Authentication

If you're prompted for credentials:

### Option A: Personal Access Token (Recommended)
1. Go to GitHub Settings → Developer settings → Personal access tokens → Tokens (classic)
2. Generate a new token with `repo` scope
3. Use your GitHub username and the token as password when prompted

### Option B: SSH (Alternative)
1. Generate SSH key: `ssh-keygen -t ed25519 -C "your_email@example.com"`
2. Add to GitHub: Settings → SSH and GPG keys → New SSH key
3. Use SSH URL: `git remote set-url origin git@github.com:YOUR_USERNAME/model-mmlu-flippoint.git`

## Step 4: Verify Upload

Visit your repository on GitHub to verify all files are uploaded correctly.

## Future Updates

To push future changes:

```bash
git add .
git commit -m "Your commit message"
git push
```

## Quick Command Reference

```bash
# Check status
git status

# See what files will be committed
git diff --cached

# View commit history
git log

# Pull latest changes (if working with others)
git pull
```


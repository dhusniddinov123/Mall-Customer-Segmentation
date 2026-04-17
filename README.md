# 🛍️ Mall Customer Segmentation (Unsupervised Learning)

An implementation of the **K-Means Clustering** algorithm to identify distinct customer segments within a retail dataset. This project demonstrates the ability to find hidden patterns in data without pre-defined labels.

## 🚀 Key Features
- **Exploratory Data Analysis:** Analyzed the relationship between annual income and spending behavior.
- **The Elbow Method:** Implemented an automated search for the optimal number of clusters ($K$) by analyzing the "Inertia" curve.
- **Feature Scaling:** Utilized `StandardScaler` to ensure the K-Means distance calculations were not biased by the magnitude of income values.
- **Customer Profiling:** Identified 5 unique segments:
    - **Target:** High Income & High Spending.
    - **Sensible:** Low Income & Low Spending.
    - **Careful:** High Income & Low Spending.
    - **Careless:** Low Income & High Spending.
    - **Standard:** Average Income & Average Spending.

## 🛠️ Technology Stack
- **Python**
- **Scikit-Learn:** KMeans and Preprocessing.
- **Matplotlib:** For cluster visualization and centroid mapping.

## 📈 Business Use-Case
By segmenting customers into these clusters, marketing teams can tailor specific campaigns. For example, the **"Target"** group receives loyalty invitations, while the **"Careless"** group receives limited-time flash-sale alerts.

---
*Created as part of my **ML Internship Journey**. This project demonstrates proficiency in unsupervised learning and strategic data grouping.*
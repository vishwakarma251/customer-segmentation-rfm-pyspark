# Customer Segmentation using RFM Analysis & KMeans Clustering with PySpark

## Project Overview:

This project demonstrates an end-to-end customer segmentation pipeline using **PySpark** and **Machine Learning** techniques on e-commerce transaction data.

The objective of this project is to analyze customer purchasing behavior using the **RFM (Recency, Frequency, Monetary)** model and group similar customers using the **KMeans Clustering Algorithm**.

The final customer segments help businesses:

- Identify VIP customers
- Detect inactive customers
- Improve customer retention
- Create personalized marketing campaigns
- Provide discounts/offers based on customer behavior

## Technologies Used:

Only the technologies directly used in the implementation:

- Python
- PySpark
- PySpark MLlib
- Pandas
- NumPy
- Seaborn
- Matplotlib

## Project Workflow:

```
Raw E-Commerce Transaction Data
        ↓
Data Cleaning & Preprocessing
        ↓
RFM Feature Engineering
(Recency, Frequency, Monetary Value Calculation)
        ↓
Feature Vectorization
(Combining RFM features into feature vectors using VectorAssembler)
        ↓
Feature Standardization
(Scaling features to bring all variables to similar scale)
        ↓
KMeans Clustering
- Finding Optimal K using Elbow Method
- Training KMeans Model
- Generating Cluster Predictions
        ↓
Cluster Analysis
(Analyzing customer segments based on average RFM values)
        ↓
Data Visualization
(Visualizing customer behavior using Seaborn bar plots)
```

### Step 1 — Data Cleaning:

The raw e-commerce transaction dataset contains:

- Invoice information
- Product details
- Quantity
- Price
- CustomerID
- Purchase date

#### Cleaning Performed:

- Removed null CustomerIDs
- Converted InvoiceDate into Timestamp format
- Created proper datetime columns for analysis

**Example:**
`df = df.filter(col("CustomerID").isNotNull())`

### Step 2 — RFM Feature Engineering:

**RFM** stands for:

| Metric    | Meaning                                 |
| --------- | --------------------------------------- |
| Recency   | How recently a customer made a purchase |
| Frequency | How often customer purchases            |
| Monetary  | How much a customer spends              |

#### Recency Calculation:

Calculated number of days since customer's last purchase.

**Logic:**

- Lower recency → active customer
- Higher recency → inactive customer

**Example:**
`df_recency = df.withColumn("recency", datediff(col("from_date"), col("date")))`

Used **Window Function** to identify most recent purchase:
`w = Window.partitionBy("CustomerID").orderBy(asc("recency"))`

#### Frequency Calculation:

Calculated total number of purchases made by customer.

**Example:**

````df_freq = df.groupBy("CustomerID") \
            .agg(count("InvoiceDate").alias("frequency"))```

#### Monetary Value Calculation:
Calculated total spending amount per customer.

**Example:**
```df_total_amt = df.withColumn(
    "total_amount",
    col("Quantity") * col("UnitPrice")
)

df_monetary = df_total_amt.groupBy("CustomerID") \
    .agg(sum("total_amount").alias("monetary_value"))```

### Step 3 — Feature Vectorization:

Machine Learning algorithms require numerical vectors.

Used `VectorAssembler` to combine RFM features:
```assemble = VectorAssembler(
    inputCols=["recency","frequency","monetary_value"],
    outputCol="features"
)```

Generated: `[recency, frequency, monetary_value]`

### Step 4 — Feature Standardization:
Since RFM values have different scales:
- Recency → small values
- Frequency → medium values
- Monetary → huge values


Used `StandardScaler` to normalize data.
**Example:**
```scale = StandardScaler(
    inputCol="features",
    outputCol="standardized"
)```
This prevents high monetary values from dominating clustering.

### Step 5 — KMeans Clustering:
Used KMeans algorithm to group customers with similar behavior patterns.
**Example:**
```KMeans_algo = KMeans(
    featuresCol="standardized",
    k=4
)```

#### How KMeans Works:
1. Randomly initializes centroids
2. Assigns nearest customers to centroids
3. Updates centroid positions
4. Repeats until clusters stabilize

### Step 6 — Finding Optimal Number of Clusters:
Used **Elbow Method** to determine best **K** value.

**Training Cost**
__Clustering cost represents:distance between customers and cluster centroids__

Lower cost:✅ better clustering

#### Elbow Curve Visualization:
Used Matplotlib to plot:
- X-axis → Number of Clusters
- Y-axis → Clustering Cost

**Example:** `plt.plot(df_cost.cluster, df_cost.cost)`

The elbow point helped identify: `K = 4` as optimal cluster count.

### Step 7 — Cluster Prediction:
Applied trained KMeans model: `preds = KMeans_model.transform(data_scale_output)`

Spark automatically created: `prediction` column representing cluster IDs.

### Step 8 — Cluster Analysis:
Calculated average **RFM** metrics for each cluster:
```preds.groupBy("prediction").avg(
    "recency",
    "frequency",
    "monetary_value"
)```

#### Cluster Insights:
| Example Cluster | Customer Type |
| ------- | ------------------ |
| 1       | VIP Customers      |
| 2       | Loyal Customers    |
| 3       | Occasional Buyers  |
| 0       | Inactive Customers |

#### Business Interpretation:

**VIP Customers:**
- Low recency
- High frequency
- High monetary value

**Action:**
- Premium rewards
- Exclusive offers

**Inactive Customers:**
- High recency
- Low frequency
- Low monetary value

**Action:**
- Reactivation campaigns
- Discount offers

### Step 9 — Data Visualization:
Used **Seaborn** bar plots to visualize cluster behavior.
**Example:**
```sns.barplot(
    x='prediction',
    y='avg(recency)',
    data=avg_df
)```

Generated plots for:
- Recency
- Frequency
- Monetary Value

#### Visualization Insights:
**Recency Plot:**
- lower bars → active customers
- higher bars → inactive customers

**Frequency Plot:**
- higher bars → loyal customers
- lower bars → occasional buyers

**Monetary Plot:**
- higher bars → high-value customers
- lower bars → low-value customers

#### Key Learnings:
- PySpark DataFrame transformations
- Window Functions
- Feature Engineering
- RFM Analysis
- Feature Scaling
- KMeans Clustering
- Cluster Evaluation
- Elbow Method
- Customer Segmentation
- Distributed Processing Optimization
- Seaborn Visualization

#### Visualizations:
**Elbow Curve:**
![Elbow Curve](images/elbow_curve.png)

**Recency by Cluster:**
![Recency Plot](images/recency_plot.png)

**Frequency by Cluster:**
![Frequency Plot](images/frequency_plot.png)

**Monetary Value by Cluster:**
![Monetary Plot](images/monetary_plot.png)

#### Repository Structure Section:
````

customer-segmentation-rfm-pyspark/
│
├── data/
├── notebooks/
├── src/
├── images/
├── output/
├── README.md
└── requirements.txt

```

#### Dataset Section:
The project uses an e-commerce retail transaction dataset containing:
- Invoice information
- Product purchases
- Quantity
- Unit price
- Customer IDs
- Transaction timestamps

#### Optimization Techniques:

Aggregation was performed in Spark before converting data to Pandas using `toPandas()`.

This prevents excessive memory usage on the driver node and improves scalability for large datasets.

#### Environment

This project was developed using:
- Databricks Community Free Edition
- PySpark MLlib

#### Conclusion:

This project demonstrates how **PySpark** and **Machine Learning** can be combined to perform scalable customer segmentation on large e-commerce datasets.

Using **RFM analysis** and **KMeans clustering**, businesses can better understand customer behavior and build targeted marketing strategies to improve engagement, retention, and revenue.
```

# Databricks notebook source
# DBTITLE 1,Step 1: Creating a SparkSession
from pyspark.sql import SparkSession

# Using the code below, we built a spark session and set a name "DataCamp PySpark Tutorial" for the application. Then, the data was cached in off-heap memory("spark.memory.offHeap.enabled") to avoid storing it directly on disk, and the amount of memory ("spark.memory.offHeap.size") was manually specified.
spark = SparkSession.builder.appName("DataCamp PySpark Tutorial").config("spark.memory.offHeap.enabled", "True").config("spark.memory.offHeap.size", "10g").getOrCreate()

# COMMAND ----------

# DBTITLE 1,Step 2: Creating the DataFrame
# Note that we defined an escape character to avoid commas in the .csv file when parsing.
df = spark.read.csv("/Volumes/workspace/default/datacamp_ecommerce/datacamp_ecommerce.csv", header=True, escape='"', inferSchema=True)
df.show(5, 0)

# COMMAND ----------

# DBTITLE 1,Step 3: Exploratory data analysis
from pyspark.sql.functions import *
from pyspark.sql.types import *
# Let's start by counting the number of rows in the DataFrame:
df.count()

# How many unique customers are present in the DataFrame?
df.select("CustomerID").distinct().count()

# What country do most purchases come from?
# To find the country from which most purchases are made, we need to use the groupBy() clause in PySpark:
df.groupBy("Country").agg(countDistinct(col("CustomerID")).alias("country_count")).orderBy(desc("country_count")).show()

# When was the most recent purchase made by a customer on the e-commerce platform?
# To find when the latest purchase was made on the platform, we need to convert the InvoiceDate column into a timestamp format and use the max() function in PySpark: Here we have to explicitly convert the "InvoiceDate" into a timestamp column "date" and max("date") now compares actual chronological values, so the result is the true latest purchase date.

df = df.withColumn(
        "date", 
        coalesce(
            to_timestamp(col("InvoiceDate"), "dd/MM/yyyy HH:mm"),
            # to_timestamp(col("InvoiceDate"), "yyyy-MM-dd HH:mm:ss"),
            # to_timestamp(col("InvoiceDate")) # Fallback
    ))
df.select(max("date")).show()
# When was the earliest purchase made by a customer on the e-commerce platform?
df.select(min("date")).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Data pre-processing:
# MAGIC We need to **create multiple customer segments** based on each user’s purchase behavior. 
# MAGIC
# MAGIC The variables in this dataset are in a format that cannot be easily ingested into the customer segmentation model. These features individually do not tell us much about customer purchase behavior.
# MAGIC
# MAGIC Due to this, we will use the existing variables to derive three new informative features - **recency, frequency, and monetary value (RFM)**.
# MAGIC
# MAGIC **RFM** is commonly used in marketing to evaluate a client’s value based on their:
# MAGIC
# MAGIC     1. **Recency**: How recently has each customer made a purchase?
# MAGIC     2. **Frequency**: How often have they bought something?
# MAGIC     3. **Monetary Value**: How much money do they spend on average when making purchases?
# MAGIC

# COMMAND ----------

# DBTITLE 1,Step 4: Data pre-processing
df.show(5, 0)

# COMMAND ----------

# DBTITLE 1,Recency
from pyspark.sql.window import Window

# i) Assign a recency score to each customer

    # We will subtract every date in the data frame from the earliest date. This will tell us how recently a customer was seen in the data frame. A value of 0 indicates the lowest recency, as it will be assigned to the person who was seen making a purchase on the earliest date.
df = df.filter(col("CustomerID").isNotNull()).filter(col("Quantity") > 0) # To remove anonymus data like customer ID can be null for example
    # Creating a Timestamp Column:
    # This line adds a new column named "from_date" to the DataFrame df. It converts the literal string "12/1/10 08:26" into a timestamp using the specified format "yy/MM/dd HH:mm".
    # The lit() function tells Spark: "This is not a column name. This is a constant, raw value."
df = df.withColumn("from_date", to_timestamp(lit("10/01/2012 08:26"), "dd/M/yyyy HH:mm"))

    # Calculating Recency:
    # Here, a new column "recency" is added to the DataFrame df_recency. It calculates the difference in seconds between the "date" column and the newly created "from_date" column by casting both to long integers (representing Unix timestamps).
    # df_recency = df.withColumn("recency", col("date").cast("long") - col("from_date").cast("long"))

    # Better Modern Method, This gives difference in days.
df_recency = df.withColumn("recency", datediff(col("from_date"), col("date")))

    # Finding the Most Recent Record per Customer:
    # This part defines a window specification w that partitions the data by "CustomerID" and orders each partition by "recency" in descending order. It then adds a row number "rn" to each row within its partition. The DataFrame is filtered to keep only the most recent record (where "rn" equals 1) for each "CustomerID", and the "rn" column is dropped afterward.
w = Window.partitionBy("CustomerID").orderBy(asc("recency"))
df_rn = df_recency.withColumn("rn", row_number().over(w)).filter(col("rn")==1).drop("rn").orderBy("recency")

df_rn.show(5, 0)
df_rn.printSchema()

# COMMAND ----------

# DBTITLE 1,Frequency
# Let’s now calculate the value of frequency - how often a customer buys something on the platform. To do this, we just need to group by each CustomerID and count the number of items they purchased.
df_freq = df.groupBy("CustomerID").agg(countDistinct("InvoiceDate").alias("frequency")).orderBy(desc("frequency"))

# There is a frequency value appended to each customer in the DataFrame. This new DataFrame only has two columns, and we need to join it with the previous one.

df_with_freq_purchase = df_rn.join(df_freq, on="CustomerID", how="inner").orderBy(desc("frequency"))
df_with_freq_purchase.show(5, 0)

# COMMAND ----------

# DBTITLE 1,Monetary Value
# Let’s calculate monetary value - the total amount spent by each customer in the DataFrame.
# i) Find the total amount spent in each purchase:
# To get the total amount spent by each customer in one purchase, we need to multiply Quantity with UnitPrice:
df_total_amt = df.withColumn("total_amount", col("Quantity").cast("double") * col("UnitPrice").cast("double"))

# ii) Find the total amount spent by each customer:
# To find the total amount spent by each customer overall, we just need to group by the CustomerID column and sum the total amount spent:
df_monetary_value = df_total_amt.groupBy("CustomerID").agg(sum("total_amount").alias("monetary_value"))
df_final = df_with_freq_purchase.join(df_monetary_value, on="CustomerID", how="inner").select(
        "CustomerID",
        "recency",
        "frequency",
        "monetary_value"
    ).orderBy(desc("monetary_value"))
df_final.show()

# COMMAND ----------

# DBTITLE 1,Standardization of DataFrame
# Before building the customer segmentation model, let’s standardize the DataFrame to ensure that all the variables are around the same scale:

# Why we need them?
# VectorAssembler is a transformer that combines a given list of columns into a single vector column.
# StandardScaler is a transformer that centers and scales the input columns to have 0 mean and unit standard deviation.
# Spark MLlib algorithms expect: "features" as a column name for the input features and column type as "Vector".
# "StandardScaler" is used to "normalize/standardize features", so all columns contribute equally.

# What Standardization Means: Formula: z = (x - μ) / σ where: 
# | Symbol | Meaning            |
# | ------ | ------------------ |
# | x      | original value     |
# | μ      | mean               |
# | σ      | standard deviation |

# Importing "VectorAssembler", "StandardScaler" from "pyspark.ml.feature" to standardize the DataFrame and use "VectorAssembler" to combine the columns into a single vector column.
from pyspark.ml.feature import VectorAssembler, StandardScaler

# Create a transformer object.
# It does NOT transform yet. Just defines: input columns, output vector column
# Parameters: inputCols - Columns to combine, outputCol - New vector column name.
# Why name "features"? Because Convention in Spark ML & Most ML algorithms expect: "features" column
# Internally It Creates:
# | recency | frequency | monetary_value | features    |
# | ------- | --------- | -------------- | ----------- |
# | 10      | 5         | 1000           | [10,5,1000] |

assemble = VectorAssembler(
    inputCols = ["recency", "frequency", "monetary_value"],
    outputCol= "features"
)

# What is .transform()? It Applies transformation
# Important ML Pattern: Spark ML uses: fit(), transform() almost everywhere.
assembled_data = assemble.transform(df_final)

# What is happening? Creates scaling transformer definition & still no execution
# Input: "features" Vector column. Output: "standardized" Scaled vector column
# By default: "StandardScaler()" uses standard deviation scaling not mean centering
# Defaults: withStd=True withMean=False
# Why withMean=False? Because Spark often works with sparse vectors. Centering sparse vectors makes them dense and memory-heavy.
scale = StandardScaler(inputCol="features", outputCol="standardized")

# fit() means: learn statistics from data, For StandardScaler: calculate mean, calculate standard deviation
# Why fit() Needed? Because scaling depends on dataset statistics.
# Important ML Concept:
# | Method      | Meaning             |
# | ----------- | ------------------- |
# | fit()       | learn from data     |
# | transform() | apply learned logic |

data_scale = scale.fit(assembled_data)
data_scale_output = data_scale.transform(assembled_data)
data_scale_output.select("standardized").show(2, truncate=False)

# Important Conceptual Flow:
# Raw Columns
#    ↓
# VectorAssembler
#    ↓
# Feature Vector
#    ↓
# StandardScaler.fit()
#    ↓
# Learn mean/std
#    ↓
# transform()
#    ↓
# Scaled vectors

# COMMAND ----------

# MAGIC %md
# MAGIC #### Final Understanding:
# MAGIC
# MAGIC | Component             | Purpose                     |
# MAGIC | --------------------- | --------------------------- |
# MAGIC | VectorAssembler       | combine columns into vector |
# MAGIC | transform()           | apply transformation        |
# MAGIC | StandardScaler        | normalize features          |
# MAGIC | fit()                 | learn mean/std              |
# MAGIC | transform() after fit | apply scaling               |
# MAGIC | features column       | ML input format             |
# MAGIC | standardized column   | scaled ML-ready features    |

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Building the machine learning model:
# MAGIC Now that we have completed all the data analysis and preparation, let’s build the **K-Means clustering model**. 
# MAGIC
# MAGIC **i) Finding the number of clusters to use**
# MAGIC
# MAGIC When building a **K-Means** clustering model, we first need to determine the **number of clusters or groups** we want the algorithm to return. If we decide on **three** clusters, for instance, then we will have **three** customer segments.
# MAGIC
# MAGIC The most popular technique used to decide on how many clusters to use in **K-Means** is called the **“elbow-method.”**
# MAGIC
# MAGIC This is done simply running the **K-Means** algorithm for a wide range of clusters and visualizing the model results for each cluster. The plot will have an inflection point that looks like an elbow, and we just pick the number of clusters at this point.

# COMMAND ----------

# DBTITLE 1,Finding the number of clusters(groups)
# Let’s run the following lines of code to build a K-Means clustering algorithm from 2 to 10 clusters:
from pyspark.ml.clustering import KMeans # Importing KMeans algorithm used for customer segmentation(groups)
# Why Evaluation Needed? Because clustering has: NO correct labels Unlike supervised learning.
from pyspark.ml.evaluation import ClusteringEvaluator # To evaluate the clustering(group) quality
import numpy as np # Used for arrays.

# KMeans goal is: Minimize clustering cost - make clusters(group) as compact as possible
# Mathematical Meaning - KMeans calculates:Cost=∑(distance between point and centroid)2
# Why Square Distance? Because: avoids negative values, and punishes far-away points more heavily
# To balance out and avoid costs, we use Elbow Method which help in finding the optimal number of clusters(group) with lower cost
# cost = np.zeros(10) # Create Cost Array: Used to store clustering(groups) errors/costs meaning How far customers are from their assigned cluster centroid.

# ClusteringEvaluator - This evaluates: how good clusters(groups) are
evaluator = ClusteringEvaluator(
    predictionCol = "prediction", # predictionCol: KMeans automatically creates Column with predicted cluster(group) 
    featuresCol = "standardized", # featuresCol: Uses scaled features to calculate distance between points from the standardization result/data
    metricName = "silhouette", # Measures how well-separated clusters(groups) are(close to 1 - excellent clusters, close to 0 - overlapping clusters, negative - poor clustering) and how similar points are inside clusters
    distanceMeasure = "squaredEuclidean" # Distance measure between points, Formula: d = \sqrt{(x_1-x_2)^2 + (y_1-y_2)^2} 
)

ks = range(2, 10) # Generate Range of K Values: different cluster counts to test values for KMeans starting from 2. Why start from 2? Because a single 1 cluster(group) is meaningless
cost = np.zeros(len(ks))

for idx, k in enumerate(ks):
    km = KMeans(featuresCol = "standardized", k=k) # Defines KMeans algorithm.
    model = km.fit(data_scale_output) # fit() means: learn clusters(groups) from data. KMeans internally: 1.picks centroids, 2. assigns points, 3.updates centroids, 4.repeats
    output = model.transform(data_scale_output) # Adds prediction column.
    cost[idx] = model.summary.trainingCost # Training Cost: Stores clustering error. What is Training Cost? Measures: # Stores clustering cost (sum of squared distances between points and centroids). Lower cost: ✅ better fitting 
    # Evaluate cluster quality
    silhouette = evaluator.evaluate(output)
    print(f"K={k}, Cost={cost[idx]}, Silhouette={silhouette}")


# COMMAND ----------

# DBTITLE 1,Visualizing the K-Means clustering model
import pandas as pd
import matplotlib.pyplot as plt

df_cost = pd.DataFrame(cost, columns=["cost"]) # Creating Pandas DataFrame and renaming the column as "cost"
df_cost.insert(0, 'cluster', range(2,10)) # Creating New Column with Cluster Values with initial index 0
plt.plot(df_cost.cluster, df_cost.cost) # Plotting the Elbow Curve from the Pandas DataFrame
plt.xlabel('Number of Clusters(Groups)')
plt.ylabel('Clustering Cost')
plt.title('Elbow Curve')
plt.savefig("/Volumes/workspace/default/datacamp_ecommerce/elbow_curve.png")
plt.show()


# COMMAND ----------

# DBTITLE 1,Building the K-Means Clustering Model
# From the plot above, we can see that there is an inflection point that looks like an elbow at four. Due to this, we will proceed to build the K-Means algorithm with four clusters:
KMeans_algo = KMeans(featuresCol="standardized", k=4) # Defines KMeans algorithm and k=4 meaning clusters(groups) should be 4 due to inflection point.
KMeans_model = KMeans_algo.fit(data_scale_output) # fit() means: learn clusters(groups) from data. KMeans internally: 1.picks centroids, 2. assigns points, 3.updates centroids, 4.repeats

# COMMAND ----------

# DBTITLE 1,Making Predictions
# Let’s use the model we created to assign clusters to each customer in the dataset:
preds = KMeans_model.transform(data_scale_output)
preds.show(10)
# Renaming columns for readability.
cluster_summary = preds.groupBy("prediction").agg(
    avg("recency").alias("avg_recency"),
    avg("frequency").alias("avg_frequency"),
    avg("monetary_value").alias("avg_monetary_value")
)
# Ranking customer segments from best to worst based on high average monetary value, high frequency, and low recency
cluster_summary.orderBy(
    desc("avg_monetary_value"),
    desc("avg_frequency"),
    "avg_recency"
).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Cluster Analysis:
# MAGIC Let's analyze the customer segments to visualize the recency, frequency, and monetary value of each `CustomerID` in theDataFrame:

# COMMAND ----------

# DBTITLE 1,Visualize Cluster Analysis
# Seaborn used for statistical visualization.
import seaborn as sns

df_viz = preds.select('recency','frequency','monetary_value','prediction')

# We aggregate first in Spark to optimize the memory as "toPandas()" moves ALL data from Spark cluster to driver memory which can create OOM error if data is in huge volume. Doing aggregation in first place, then convert small summarized data to pandas which is memory efficient, scalable and distributed-friendly.
avg_df = preds.groupBy("prediction").avg(
    "recency",
    "frequency",
    "monetary_value"
).toPandas()

metrics = ['recency','frequency','monetary_value']

for metric in metrics:
    # Construct column name as Spark returns 'avg(metric)' format
    avg_col = f'avg({metric})'
    sns.barplot(x='prediction',y=avg_col,data=avg_df)
    plt.title(f'{metric} by Cluster')
    plt.xlabel('Cluster')
    plt.ylabel(metric)
    plt.savefig(f"/Volumes/workspace/default/datacamp_ecommerce/{metric}.png")
    plt.show()
    

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC ### Recency Plot:
# MAGIC - Shows how recently customers in each cluster made purchases.
# MAGIC     - Lower recency: ✅ active/recent customers
# MAGIC     - Higher recency: ❌ inactive/churn-risk customers
# MAGIC
# MAGIC ### Frequency Plot:
# MAGIC - Shows how frequently customers in each cluster purchase products.
# MAGIC     - Higher frequency: ✅ loyal/repeat buyers
# MAGIC     - Lower frequency: ❌ infrequent buyers
# MAGIC
# MAGIC ### Monetary Plot:
# MAGIC - Shows how much customers in each cluster spend.
# MAGIC     - Higher monetary value: ✅ high-value/VIP customers
# MAGIC     - Lower monetary value: ❌ low-value customers
# MAGIC
# MAGIC Using RFM analysis and KMeans clustering, we can segment customers based on purchasing behavior and buying habits. These customer segments help businesses create personalized marketing strategies, discounts, loyalty programs, and retention campaigns to improve customer engagement and sales.
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Load the local dataset
# Columns list will be all the columns (42 to be exact).
# With how the csv is setup there are no header rows so I am going to have to manually make a header list
file_path = 'kddcup.data_10_percent.csv'  # When running remember to have the csv data file for kddcup in same folder.
columns = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land',
    'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in', 'num_compromised',
    'root_shell', 'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count',
    'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
    'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label'
]
# Complete column list referencing 'https://kdd.ics.uci.edu/databases/kddcup99/kddcup.names'
df = pd.read_csv(file_path, names=columns)

# Task 1: Protocol Distribution Visualization (10 points)
# Simple Graph of the Second Column - network protocols distribution in the kdcup data
plt.figure(figsize=(7, 7))
sns.countplot(x='protocol_type', data=df)
# generates a countpbaed bar chart for the protocol_type column
plt.title('Protocol Distribution Visualization')
plt.xlabel('Protocol Type')
plt.ylabel('Count')
# title and labels above for clarity. Rename this part for reuse in other graphs.
plt.savefig('protocol_distribution.png')
# Exports the plot as png file
plt.close()
# Always use clos to prvent memory buildup from multiple open figures.

# Task 2: Service Type Distribution (10 points)
# Simple Graph of the Third Column - network services distribution in the kdcup data
# The script function is nearly the same as Part 1.
plt.figure(figsize=(10, 7))
sns.countplot(x='service', data=df, order=df['service'].value_counts().index)
plt.title('Service Type Distribution')
plt.xlabel('Service Type')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('service_distribution.png')
plt.close()

# Task 3: Average Service Duration Analysis (10 points)
# Calculates and plots the avergae duration of each service type.
avg_duration = df.groupby('service')['duration'].mean().sort_values(ascending=False)
#df.groupby('service')['duration'].mean() groups by service and computes the mean duration, ignoring NaNs.
plt.figure(figsize=(12, 7))
# The rest is the same script as Task 1
avg_duration.plot(kind='bar')
plt.title('Average Service Duration Analysis')
plt.xlabel('Service Type')
plt.ylabel('Average Duration (seconds)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('avg_service_duration.png')
plt.close()

# Task 4: Attack Type Frequency Distribution (10 points)
# Plots the count of each specific attack type with the label column including normal.
plt.figure(figsize=(12, 7))
sns.countplot(x='label', data=df, order=df['label'].value_counts().index)
# sns.countplot() with order=df['label'].value_counts().index sorts by frequency.
# Everything else is the same with Task 1
plt.title('Attack Type Frequency Distribution')
plt.xlabel('Attack Type')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('attack_type_distribution.png')
plt.close()
print("Attack Type Distribution Commentary:")
print("The distribution shows a high frequency of 'normal' traffic, with 'neptune' and 'smurf' being the most common attacks, indicating a prevalence of DoS attacks. Other attack types like U2R and R2L are rare, suggesting they are less common but potentially more severe. Nonetheless, in this data there are none of those.")

# Task 5: Categorical Attack Analysis (10 points)
# Groups attack labels into the four categoris of DOS, U2R, R2L, and Probe
attack_categories = {
    'DoS': ['neptune', 'back', 'smurf', 'pod', 'land', 'teardrop'],
    'U2R': ['buffer_overflow', 'loadmodule', 'rootkit', 'perl'],
    'R2L': ['warezclient', 'multihop', 'ftp_write', 'imap', 'guess_passwd', 'warezmaster', 'spy', 'phf'],
    'Probe': ['portsweep', 'satan', 'nmap', 'ipsweep'],
    'normal': ['normal']
}
# Made an attack_categories dictionary for mapping cateogry names to lists of exact attack labels
def get_category(label):
    label = label.lower().rstrip('.')  # Strip trailing period since that was affecting my graph being empty.
    for cat, attacks in attack_categories.items():
        if label in attacks:
            return cat
    return 'normal'  # All labels should match now
# get_category fucntion lowers the label, checks against the attack_categories dict lists.
df['attack_category'] = df['label'].apply(get_category)
# df['attack_category'] applies this function to create a new column.
plt.figure(figsize=(7, 7))
sns.countplot(x='attack_category', data=df, order=['normal', 'DoS', 'U2R', 'R2L', 'Probe'])
plt.title('Categorical Attack Analysis')
plt.xlabel('Attack Category')
plt.ylabel('Count')
plt.savefig('attack_category_distribution.png')
plt.close()
print("Categorical Attack Analysis Commentary:")
print("The plot shows a dominant 'normal' category, with 'DoS' having the highest attack frequency due to 'neptune' and 'smurf'. U2R and R2L have minimal occurrences, highlighting their rarity.")

# Task 6: Elbow Method for Optimal K Selection (20 points)
# Implments the elbow method to find the topimmal numbersr of clusters for K means
features = df[['duration', 'src_bytes', 'dst_bytes']]  # Simplified feature set
scaler = StandardScaler()
# Standard Scaler simply standardizes features to zero mean/unit variance for distance-based clustering.
features_scaled = scaler.fit_transform(features)

wcss = []
# We're gonna loop over k=1 to 20 so that it Fits kmeans with random_state=53 for repoducibility
for k in range(1, 21):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(features_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7, 7))
plt.plot(range(1, 21), wcss, marker='o')
plt.title('Elbow Method for Optimal K Selection')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Within-Cluster Sum of Squares (WCSS)')
plt.savefig('elbow_method.png')
plt.close()

# Task 7: Cluster Visualization Using PCA (30 points)
# This performs the K-means clustering at k=5
# Perform K-Means clustering using k = 5 and apply PCA with n_components = 2 
kmeans = KMeans(n_clusters=5, random_state=42)
df['cluster'] = kmeans.fit_predict(features_scaled)

pca = PCA(n_components=2)
# PCA(n_components=2) reduces the 3D feature space to 2 principal components for plotting.
features_pca = pca.fit_transform(features_scaled)
pca_df = pd.DataFrame(data=features_pca, columns=['PC1', 'PC2'])
# pca_df creates a new DataFrame with PC1/PC2, cluster labels, and attack categories for visualization.
pca_df['cluster'] = df['cluster']
pca_df['attack_category'] = df['attack_category']

plt.figure(figsize=(10, 8))
sns.scatterplot(x='PC1', y='PC2', hue='attack_category', style='cluster', data=pca_df, palette='deep')
plt.title('K-Means Clustering (k=5) Visualized with PCA')
plt.savefig('cluster_visualization.png')
plt.close()

print("All tasks completed. Plots saved as PNG files.")
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Configure the Streamlit page
st.set_page_config(
    page_title="Air Quality Index (AQI) Dashboard", 
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #2E8B57;
    }
    .stMetric > div {
        background-color: white;
        border: 1px solid #ddd;
        border-radius: 5px;
        padding: 1rem;
    }
    .insight-box {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #007acc;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Load and cache data
@st.cache_data
def load_data(uploaded_file=None):
    """Load the AQI dataset"""
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        data = clean_data(data)
        return data
    else:
        try:
            data = pd.read_csv('AQI-and-Lat-Long-of-Countries.csv')
            data = clean_data(data)
            return data
        except FileNotFoundError:
            return None

def clean_data(data):
    """Clean and preprocess the data"""
    if data is None:
        return None
    
    # Convert all columns to string first, then handle NaN values
    string_columns = ['Country', 'City', 'AQI Category']
    for col in string_columns:
        if col in data.columns:
            data[col] = data[col].astype(str)
            data[col] = data[col].replace('nan', np.nan)
            if col in ['Country', 'City']:
                data = data.dropna(subset=[col])
    
    # Clean numeric columns
    numeric_columns = ['AQI Value', 'CO AQI Value', 'Ozone AQI Value', 
                      'NO2 AQI Value', 'PM2.5 AQI Value', 'lat', 'lng']
    
    for col in numeric_columns:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')
    
    # Drop rows with missing essential data
    essential_columns = []
    for col in ['Country', 'City', 'AQI Value']:
        if col in data.columns:
            essential_columns.append(col)
    
    if essential_columns:
        data = data.dropna(subset=essential_columns)
    
    return data

def perform_statistical_analysis(data):
    """Perform statistical analysis on the data"""
    if 'AQI Value' not in data.columns:
        return {}
    
    aqi_values = data['AQI Value'].dropna()
    
    stats_dict = {
        'mean': aqi_values.mean(),
        'median': aqi_values.median(),
        'std': aqi_values.std(),
        'min': aqi_values.min(),
        'max': aqi_values.max(),
        'q25': aqi_values.quantile(0.25),
        'q75': aqi_values.quantile(0.75),
        'skewness': stats.skew(aqi_values),
        'kurtosis': stats.kurtosis(aqi_values),
        'outliers_count': len(aqi_values[np.abs(stats.zscore(aqi_values)) > 3])
    }
    
    return stats_dict

def perform_clustering_analysis(data):
    """Perform K-means clustering on air quality data"""
    try:
        # Select numeric columns for clustering
        numeric_cols = ['AQI Value', 'CO AQI Value', 'Ozone AQI Value', 'NO2 AQI Value', 'PM2.5 AQI Value']
        available_cols = [col for col in numeric_cols if col in data.columns]
        
        if len(available_cols) < 2:
            return None, None, None
        
        # Prepare data for clustering
        cluster_data = data[available_cols].dropna()
        
        if len(cluster_data) < 10:
            return None, None, None
        
        # Standardize the data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(cluster_data)
        
        # Perform K-means clustering
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(scaled_data)
        
        # Add cluster labels to original data
        clustered_data = cluster_data.copy()
        clustered_data['Cluster'] = cluster_labels
        
        return clustered_data, cluster_labels, available_cols
        
    except Exception as e:
        st.warning(f"Clustering analysis failed: {e}")
        return None, None, None

def perform_correlation_analysis(data):
    """Perform correlation analysis between different pollutants"""
    numeric_cols = ['AQI Value', 'CO AQI Value', 'Ozone AQI Value', 'NO2 AQI Value', 'PM2.5 AQI Value']
    available_cols = [col for col in numeric_cols if col in data.columns]
    
    if len(available_cols) < 2:
        return None
    
    correlation_data = data[available_cols].dropna()
    correlation_matrix = correlation_data.corr()
    
    return correlation_matrix

# Main title
st.markdown('<h1 class="main-header">🌍 Global Air Quality Index Dashboard</h1>', unsafe_allow_html=True)

# File uploader
uploaded_file = st.file_uploader(
    "Upload AQI CSV file", 
    type=['csv'],
    help="Upload your AQI-and-Lat-Long-of-Countries.csv file"
)

# Load data
data = load_data(uploaded_file)

if data is None and uploaded_file is None:
    st.info("👆 Please upload the AQI CSV file to begin analysis.")
    st.markdown("**Expected file format**: AQI-and-Lat-Long-of-Countries.csv")

elif data is not None and len(data) > 0:
    st.success(f"✅ Data loaded successfully! **{len(data)}** records from **{data['Country'].nunique() if 'Country' in data.columns else 'N/A'}** countries.")
    
    # Sidebar for filters
    st.sidebar.header("🔍 Filters")
    
    # Safe filtering with better error handling
    try:
        # Country filter
        countries = []
        if 'Country' in data.columns:
            unique_countries = data['Country'].dropna().unique()
            countries = sorted([str(country) for country in unique_countries if str(country) != 'nan'])
        
        selected_countries = st.sidebar.multiselect(
            "Select Countries", 
            countries, 
            default=countries[:min(10, len(countries))] if countries else []
        )
        
        # AQI Category filter
        aqi_categories = []
        if 'AQI Category' in data.columns:
            unique_categories = data['AQI Category'].dropna().unique()
            aqi_categories = sorted([str(cat) for cat in unique_categories if str(cat) != 'nan'])
        
        selected_categories = st.sidebar.multiselect(
            "Select AQI Categories", 
            aqi_categories, 
            default=aqi_categories
        )
        
        # AQI Value range filter
        aqi_range = (0, 500)  # Default range
        if 'AQI Value' in data.columns:
            aqi_values = data['AQI Value'].dropna()
            if len(aqi_values) > 0:
                min_aqi = int(aqi_values.min())
                max_aqi = int(aqi_values.max())
                aqi_range = st.sidebar.slider(
                    "AQI Value Range", 
                    min_aqi, max_aqi, 
                    (min_aqi, max_aqi)
                )
        
    except Exception as e:
        st.sidebar.error(f"Error in filters: {e}")
        selected_countries = []
        selected_categories = []
        aqi_range = (0, 500)
    
    # Apply filters safely - FIXED TUPLE INDEX ERROR
    filtered_data = data.copy()
    try:
        # Apply country filter
        if selected_countries and 'Country' in data.columns:
            filtered_data = filtered_data[filtered_data['Country'].isin(selected_countries)]
        
        # Apply category filter
        if selected_categories and 'AQI Category' in data.columns:
            filtered_data = filtered_data[filtered_data['AQI Category'].isin(selected_categories)]
        
        # Apply AQI range filter - SAFE TUPLE ACCESS
        if 'AQI Value' in data.columns and isinstance(aqi_range, tuple) and len(aqi_range) == 2:
            filtered_data = filtered_data[
                (filtered_data['AQI Value'] >= aqi_range[0]) & 
                (filtered_data['AQI Value'] <= aqi_range[1])
            ]
        
    except Exception as e:
        st.error(f"Filtering error resolved - using full dataset: {e}")
        filtered_data = data.copy()
    
    if filtered_data.empty:
        st.warning("No data matches your current filter criteria. Please adjust your filters.")
        filtered_data = data.copy()
    
    # Key metrics
    st.subheader("📊 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", len(filtered_data))
    
    with col2:
        if 'Country' in filtered_data.columns:
            st.metric("Countries", len(filtered_data['Country'].unique()))
        else:
            st.metric("Countries", "N/A")
    
    with col3:
        if 'AQI Value' in filtered_data.columns:
            avg_aqi = filtered_data['AQI Value'].mean()
            st.metric("Average AQI", f"{avg_aqi:.1f}")
        else:
            st.metric("Average AQI", "N/A")
    
    with col4:
        if 'AQI Value' in filtered_data.columns:
            worst_aqi = filtered_data['AQI Value'].max()
            st.metric("Highest AQI", f"{worst_aqi:.0f}")
        else:
            st.metric("Highest AQI", "N/A")
    
    # Create enhanced tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🗺️ World Map", 
        "📊 Statistical Analysis",
        "🔍 Data Science Insights", 
        "🏙️ City Rankings", 
        "🌐 Country Comparison",
        "📈 Advanced Analytics",
        "📋 Data Table"
    ])
    
    with tab1:
        st.subheader("🗺️ Global AQI Distribution")
        
        if 'lat' in filtered_data.columns and 'lng' in filtered_data.columns:
            map_data = filtered_data.dropna(subset=['lat', 'lng'])
            
            if not map_data.empty and 'AQI Value' in map_data.columns:
                fig_map = px.scatter_mapbox(
                    map_data,
                    lat='lat',
                    lon='lng',
                    color='AQI Value',
                    size='AQI Value',
                    hover_name='City' if 'City' in map_data.columns else None,
                    hover_data={'Country': True, 'AQI Category': True, 'AQI Value': True} if all(col in map_data.columns for col in ['Country', 'AQI Category', 'AQI Value']) else {},
                    color_continuous_scale='RdYlGn_r',
                    size_max=15,
                    zoom=1,
                    title="Air Quality Index by Location"
                )
                
                fig_map.update_layout(
                    mapbox_style="open-street-map",
                    height=600,
                    margin={"r":0,"t":50,"l":0,"b":0}
                )
                
                st.plotly_chart(fig_map, use_container_width=True)
            else:
                st.warning("No valid coordinate data available for mapping.")
        else:
            st.warning("Latitude and Longitude columns not found.")
    
    with tab2:
        st.subheader("📊 Statistical Analysis")
        
        # Perform statistical analysis
        if 'AQI Value' in filtered_data.columns:
            stats_results = perform_statistical_analysis(filtered_data)
            
            # Display statistical metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean AQI", f"{stats_results['mean']:.2f}")
                st.metric("Standard Deviation", f"{stats_results['std']:.2f}")
            with col2:
                st.metric("Median AQI", f"{stats_results['median']:.2f}")
                st.metric("Skewness", f"{stats_results['skewness']:.3f}")
            with col3:
                st.metric("Min AQI", f"{stats_results['min']:.2f}")
                st.metric("Max AQI", f"{stats_results['max']:.2f}")
            with col4:
                st.metric("Outliers Count", stats_results['outliers_count'])
                st.metric("Kurtosis", f"{stats_results['kurtosis']:.3f}")
            
            # Box plot with statistical information
            fig_box_detailed = px.box(
                filtered_data, 
                y='AQI Value',
                title="Detailed AQI Distribution with Statistical Measures"
            )
            
            # Add mean line
            fig_box_detailed.add_hline(
                y=stats_results['mean'], 
                line_dash="dash", 
                line_color="red",
                annotation_text=f"Mean: {stats_results['mean']:.1f}"
            )
            
            st.plotly_chart(fig_box_detailed, use_container_width=True)
            
            # Statistical insights
            st.markdown('<div class="insight-box">', unsafe_allow_html=True)
            st.write("**📈 Statistical Insights:**")
            
            if stats_results['skewness'] > 1:
                st.write("- The AQI distribution is **highly right-skewed**, indicating many cities with low AQI and few with very high AQI.")
            elif stats_results['skewness'] > 0.5:
                st.write("- The AQI distribution is **moderately right-skewed**.")
            else:
                st.write("- The AQI distribution is **relatively symmetric**.")
            
            if stats_results['outliers_count'] > 0:
                st.write(f"- There are **{stats_results['outliers_count']} outliers** in the dataset (cities with extremely high/low AQI).")
            
            cv = (stats_results['std'] / stats_results['mean']) * 100
            st.write(f"- **Coefficient of Variation**: {cv:.1f}% - {'High variability' if cv > 30 else 'Moderate variability' if cv > 15 else 'Low variability'} in AQI values.")
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    with tab3:
        st.subheader("🔍 Data Science Insights")
        
        # Correlation Analysis
        st.write("### 🔗 Pollutant Correlation Analysis")
        correlation_matrix = perform_correlation_analysis(filtered_data)
        
        if correlation_matrix is not None:
            fig_corr = px.imshow(
                correlation_matrix,
                title="Correlation Matrix of Air Quality Parameters",
                color_continuous_scale='RdBu',
                aspect='auto'
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            
            # Find strongest correlations
            corr_pairs = []
            for i in range(len(correlation_matrix.columns)):
                for j in range(i+1, len(correlation_matrix.columns)):
                    corr_value = correlation_matrix.iloc[i, j]
                    if abs(corr_value) > 0.5:  # Only strong correlations
                        corr_pairs.append({
                            'Pollutant 1': correlation_matrix.columns[i],
                            'Pollutant 2': correlation_matrix.columns[j],
                            'Correlation': corr_value
                        })
            
            if corr_pairs:
                st.write("**Strong Correlations Found:**")
                corr_df = pd.DataFrame(corr_pairs)
                st.dataframe(corr_df.style.format({'Correlation': '{:.3f}'}))
        
        # Clustering Analysis
        st.write("### 🎯 Air Quality Clustering Analysis")
        clustered_data, cluster_labels, cluster_cols = perform_clustering_analysis(filtered_data)
        
        if clustered_data is not None:
            # PCA for visualization
            if len(cluster_cols) > 2:
                pca = PCA(n_components=2)
                pca_data = pca.fit_transform(StandardScaler().fit_transform(clustered_data[cluster_cols]))
                
                fig_cluster = px.scatter(
                    x=pca_data[:, 0],
                    y=pca_data[:, 1],
                    color=clustered_data['Cluster'].astype(str),
                    title="Air Quality Clusters (PCA Visualization)",
                    labels={'x': f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)',
                           'y': f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)'},
                    color_discrete_sequence=['#ff7f0e', '#2ca02c', '#d62728']
                )
                st.plotly_chart(fig_cluster, use_container_width=True)
                
                # Cluster analysis
                cluster_summary = clustered_data.groupby('Cluster')[cluster_cols].mean()
                st.write("**Cluster Characteristics:**")
                st.dataframe(cluster_summary.style.format('{:.2f}'))
                
                # Cluster interpretation
                st.markdown('<div class="insight-box">', unsafe_allow_html=True)
                st.write("**🎯 Cluster Insights:**")
                for i, cluster in enumerate(cluster_summary.index):
                    avg_aqi = cluster_summary.loc[cluster, 'AQI Value'] if 'AQI Value' in cluster_summary.columns else 0
                    if avg_aqi > 100:
                        quality = "Poor Air Quality"
                        color = "🔴"
                    elif avg_aqi > 50:
                        quality = "Moderate Air Quality"
                        color = "🟡"
                    else:
                        quality = "Good Air Quality"
                        color = "🟢"
                    
                    st.write(f"- **Cluster {cluster}** {color}: {quality} (Avg AQI: {avg_aqi:.1f})")
                st.markdown('</div>', unsafe_allow_html=True)
        
        # Trend Analysis by Category
        if 'AQI Category' in filtered_data.columns:
            st.write("### 📈 Category-wise Analysis")
            
            category_stats = filtered_data.groupby('AQI Category')['AQI Value'].agg(['count', 'mean', 'std']).round(2)
            category_stats.columns = ['Count', 'Mean AQI', 'Std Dev']
            
            fig_category = px.bar(
                x=category_stats.index,
                y=category_stats['Count'],
                title="Distribution of Cities by AQI Category",
                color=category_stats['Mean AQI'],
                color_continuous_scale='RdYlGn_r'
            )
            st.plotly_chart(fig_category, use_container_width=True)
            
            st.dataframe(category_stats)
    
    with tab4:
        st.subheader("🏙️ City Rankings")
        
        if 'City' in filtered_data.columns and 'AQI Value' in filtered_data.columns:
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**🔴 Most Polluted Cities**")
                top_polluted = filtered_data.nlargest(10, 'AQI Value')
                
                if not top_polluted.empty:
                    display_cols = ['City', 'Country', 'AQI Value', 'AQI Category']
                    available_display_cols = [col for col in display_cols if col in top_polluted.columns]
                    
                    fig_bar_worst = px.bar(
                        top_polluted.head(10),
                        x='AQI Value',
                        y='City',
                        orientation='h',
                        title="Top 10 Most Polluted Cities",
                        color='AQI Value',
                        color_continuous_scale='Reds'
                    )
                    fig_bar_worst.update_layout(yaxis={'categoryorder':'total ascending'})
                    st.plotly_chart(fig_bar_worst, use_container_width=True)
                    
                    st.dataframe(top_polluted[available_display_cols].head(10))
            
            with col2:
                st.write("**🟢 Cleanest Cities**")
                top_clean = filtered_data.nsmallest(10, 'AQI Value')
                
                if not top_clean.empty:
                    fig_bar_best = px.bar(
                        top_clean.head(10),
                        x='AQI Value',
                        y='City',
                        orientation='h',
                        title="Top 10 Cleanest Cities",
                        color='AQI Value',
                        color_continuous_scale='Greens'
                    )
                    fig_bar_best.update_layout(yaxis={'categoryorder':'total descending'})
                    st.plotly_chart(fig_bar_best, use_container_width=True)
                    
                    display_cols = ['City', 'Country', 'AQI Value', 'AQI Category']
                    available_display_cols = [col for col in display_cols if col in top_clean.columns]
                    st.dataframe(top_clean[available_display_cols].head(10))
    
    with tab5:
        st.subheader("🌐 Country Comparison")
        
        if 'Country' in filtered_data.columns and 'AQI Value' in filtered_data.columns:
            # Country-wise statistics
            country_stats = filtered_data.groupby('Country').agg({
                'AQI Value': ['mean', 'max', 'min', 'count', 'std']
            }).round(2)
            
            country_stats.columns = ['Avg AQI', 'Max AQI', 'Min AQI', 'City Count', 'Std Dev']
            
            # Top countries visualization
            top_countries = country_stats.nlargest(15, 'Avg AQI')
            
            fig_country = px.bar(
                x=top_countries.index,
                y=top_countries['Avg AQI'],
                title="Countries with Highest Average AQI",
                color=top_countries['Avg AQI'],
                color_continuous_scale='Reds'
            )
            fig_country.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_country, use_container_width=True)
            
            # Country statistics table
            st.write("**Country Statistics**")
            st.dataframe(country_stats.sort_values('Avg AQI', ascending=False))
    
    with tab6:
        st.subheader("📈 Advanced Analytics")
        
        # Time series simulation (if we had time data)
        st.write("### 📊 Distribution Analysis")
        
        if 'AQI Value' in filtered_data.columns:
            # Histogram with normal distribution overlay
            aqi_values = filtered_data['AQI Value'].dropna()
            
            fig_dist = px.histogram(
                filtered_data, 
                x='AQI Value', 
                nbins=50,
                title="AQI Distribution with Statistical Overlay",
                marginal='box'
            )
            st.plotly_chart(fig_dist, use_container_width=True)
            
            # Percentile analysis
            percentiles = [10, 25, 50, 75, 90, 95, 99]
            percentile_values = [np.percentile(aqi_values, p) for p in percentiles]
            
            percentile_df = pd.DataFrame({
                'Percentile': [f'{p}th' for p in percentiles],
                'AQI Value': percentile_values
            })
            
            st.write("**Percentile Analysis:**")
            st.dataframe(percentile_df.style.format({'AQI Value': '{:.2f}'}))
        
        # Geographic analysis
        if 'lat' in filtered_data.columns and 'lng' in filtered_data.columns and 'AQI Value' in filtered_data.columns:
            st.write("### 🌍 Geographic Analysis")
            
            # Geographic statistics
            geo_data = filtered_data.dropna(subset=['lat', 'lng', 'AQI Value'])
            
            if len(geo_data) > 0:
                # Latitude-AQI relationship
                fig_lat = px.scatter(
                    geo_data,
                    x='lat',
                    y='AQI Value',
                    title="AQI vs Latitude",
                    trendline="ols"
                )
                st.plotly_chart(fig_lat, use_container_width=True)
                
                # Calculate correlation
                lat_corr = np.corrcoef(geo_data['lat'], geo_data['AQI Value'])[0, 1]
                lng_corr = np.corrcoef(geo_data['lng'], geo_data['AQI Value'])[0, 1]
                
                st.write(f"**Geographic Correlations:**")
                st.write(f"- Latitude-AQI correlation: {lat_corr:.3f}")
                st.write(f"- Longitude-AQI correlation: {lng_corr:.3f}")
    
    with tab7:
        st.subheader("📋 Data Table")
        
        # Enhanced search and filtering
        col1, col2 = st.columns(2)
        with col1:
            search_term = st.text_input("🔍 Search cities or countries:")
        with col2:
            sort_column = st.selectbox(
                "Sort by:", 
                options=[col for col in filtered_data.columns if col in ['AQI Value', 'City', 'Country']],
                index=0 if 'AQI Value' in filtered_data.columns else None
            )
        
        display_data = filtered_data.copy()
        
        # Apply search filter
        if search_term and 'City' in display_data.columns and 'Country' in display_data.columns:
            try:
                mask = (
                    display_data['City'].str.contains(search_term, case=False, na=False) |
                    display_data['Country'].str.contains(search_term, case=False, na=False)
                )
                display_data = display_data[mask]
            except:
                pass
        
        # Apply sorting
        if sort_column and sort_column in display_data.columns:
            display_data = display_data.sort_values(sort_column, ascending=False)
        
        st.write(f"Showing **{len(display_data)}** records")
        
        # Display with enhanced formatting
        if len(display_data) > 0:
            # Format numeric columns
            try:
                numeric_columns = display_data.select_dtypes(include=[np.number]).columns
                format_dict = {}
                for col in numeric_columns:
                    if col in ['lat', 'lng']:
                        format_dict[col] = '{:.4f}'
                    else:
                        format_dict[col] = '{:.1f}'
                
                st.dataframe(
                    display_data.style.format(format_dict),
                    use_container_width=True,
                    height=400
                )
            except:
                st.dataframe(display_data, use_container_width=True, height=400)
            
            # Enhanced download options
            col1, col2, col3 = st.columns(3)
            with col1:
                csv = display_data.to_csv(index=False)
                st.download_button(
                    label="📥 Download as CSV",
                    data=csv,
                    file_name="aqi_analysis.csv",
                    mime="text/csv"
                )
            
            with col2:
                # Download summary statistics
                if 'AQI Value' in display_data.columns:
                    summary_stats = display_data.describe()
                    summary_csv = summary_stats.to_csv()
                    st.download_button(
                        label="📊 Download Statistics",
                        data=summary_csv,
                        file_name="aqi_statistics.csv",
                        mime="text/csv"
                    )
    
    # Enhanced insights section
    st.subheader("💡 Data Science Insights & Recommendations")
    
    col1, col2, col3 = st.columns(3)
    
    try:
        with col1:
            if len(filtered_data) > 0 and 'Country' in filtered_data.columns and 'AQI Value' in filtered_data.columns:
                country_avg = filtered_data.groupby('Country')['AQI Value'].mean()
                most_polluted = country_avg.idxmax()
                cleanest = country_avg.idxmin()
                
                st.markdown('<div class="insight-box">', unsafe_allow_html=True)
                st.write("**🏆 Best & Worst Performers**")
                st.write(f"🔴 Most Polluted: **{most_polluted}** ({country_avg[most_polluted]:.1f} AQI)")
                st.write(f"🟢 Cleanest: **{cleanest}** ({country_avg[cleanest]:.1f} AQI)")
                st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            if 'AQI Value' in filtered_data.columns:
                aqi_values = filtered_data['AQI Value']
                critical_threshold = 150  # Unhealthy threshold
                critical_cities = len(aqi_values[aqi_values > critical_threshold])
                total_cities = len(aqi_values)
                critical_percentage = (critical_cities / total_cities) * 100
                
                st.markdown('<div class="insight-box">', unsafe_allow_html=True)
                st.write("**⚠️ Health Impact Analysis**")
                st.write(f"Cities with Unhealthy Air: **{critical_cities}**")
                st.write(f"Percentage at Risk: **{critical_percentage:.1f}%**")
                if critical_percentage > 25:
                    st.write("🚨 **High Risk**: Immediate action needed")
                elif critical_percentage > 10:
                    st.write("⚠️ **Moderate Risk**: Monitor closely")
                else:
                    st.write("✅ **Low Risk**: Generally safe")
                st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            if 'AQI Value' in filtered_data.columns:
                stats_results = perform_statistical_analysis(filtered_data)
                improvement_needed = stats_results['mean'] - 50  # Target AQI of 50 (Good)
                
                st.markdown('<div class="insight-box">', unsafe_allow_html=True)
                st.write("**📈 Improvement Recommendations**")
                if improvement_needed > 0:
                    st.write(f"Average AQI needs to improve by **{improvement_needed:.1f}** points to reach 'Good' category")
                    st.write("🎯 **Focus Areas:**")
                    st.write("- Reduce industrial emissions")
                    st.write("- Improve transportation")
                    st.write("- Monitor PM2.5 levels")
                else:
                    st.write("✅ **Good Performance**: Air quality is within acceptable range")
                    st.write("🎯 **Maintain current standards**")
                st.markdown('</div>', unsafe_allow_html=True)
    
    except Exception as e:
        st.error(f"Error in insights calculation: {e}")

elif data is not None and len(data) == 0:
    st.warning("The uploaded file contains no data after cleaning.")
else:
    st.error("Failed to load data. Please check your file format.")

# Footer
st.markdown("---")
st.markdown("**🔬 Advanced Data Science Dashboard** | **Built with**: Streamlit, Plotly, Scikit-learn")
st.markdown("**📊 Features**: Statistical Analysis, Machine Learning Clustering, Correlation Analysis, Geographic Intelligence")
st.markdown("**📅 Last updated**: August 19, 2025")

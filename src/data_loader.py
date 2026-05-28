import pandas as pd

def load_content_library():
    """
    Returns a production dataset of items with rich descriptive attributes 
    representing the available library for recommendation.
    """
    data = {
        'Course ID': ['CRS-101', 'CRS-102', 'CRS-103', 'CRS-104', 'CRS-105', 'CRS-106', 'CRS-107'],
        'Title': [
            'Mastering Data Structures & Algorithms in Java',
            'Deep Learning: Neural Networks & Tensors Optimization',
            'Advanced Python Programming & Cloud Automation',
            'Modern Full-Stack Web Design & Development',
            'Enterprise Cloud Architecture & DevOps Automation',
            'Foundations of Artificial Intelligence & Machine Learning',
            'Frontend Engineering with React & Modern Web Layouts'
        ],
        'Category': ['Software Engineering', 'Data Science/AI', 'Cloud Computing', 'Web Development', 'DevOps', 'Data Science/AI', 'Web Development'],
        'Description': [
            'Learn low-level memory handling, time complexity analysis, Java paradigms, and advanced sorting algorithms.',
            'Build deep multi-layered neural networks, optimize backend mathematical tensors, and train vision models.',
            'Write highly parallel scripts in Python, manage system automation protocols, and deploy to serverless cloud environments.',
            'Design scalable user interfaces using modern web design practices, CSS layout algorithms, and frontend responsiveness.',
            'Deploy secure enterprise networks, manage infrastructure as code, cloud containerization, and configuration automation.',
            'Comprehensive overview of foundational predictive systems, supervised classification models, data processing, and basic AI logic.',
            'Master component lifecycle designs, single page application architectures, frontend web design elements, and JavaScript.'
        ],
        'Tags': [
            'java algorithms data-structures coding core-programming',
            'neural-networks tensors-optimization python machine-learning ai deep-learning',
            'python automation cloud scripting serverless infrastructure',
            'web-design frontend html css javascript full-stack',
            'cloud automation devops network-architecture security docker',
            'ai machine-learning python algorithms data-handling data-science',
            'web-design frontend web-development javascript react code'
        ]
    }
    return pd.DataFrame(data)

def combine_features(row):
    """
    Combines fields to extract maximum semantic content from every item.
    """
    return f"{row['Title']} {row['Category']} {row['Description']} {row['Tags']}".lower()
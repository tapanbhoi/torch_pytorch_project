pipeline {
    agent any

    options {
        buildDiscarder(logRotator(numToKeepStr: '20', artifactNumToKeepStr: '10'))
        disableConcurrentBuilds()
        timestamps()
        timeout(time: 30, unit: 'MINUTES')
    }

    stages {
        stage('Environment') {
            steps {
                sh '''
                    python3 --version
                    python3 main.py setup-dev
                '''
            }
        }

        stage('Lint') {
            steps {
                sh 'python3 main.py lint'
            }
        }

        stage('Tests') {
            steps {
                sh 'python3 main.py test'
            }
        }

        stage('Train Smoke Model') {
            steps {
                sh 'python3 main.py train -- --epochs 3 --samples 96'
            }
        }

        stage('vLLM Integration Check') {
            steps {
                sh 'python3 main.py vllm -- check || true'
            }
        }
    }

    post {
        always {
            junit allowEmptyResults: true, testResults: 'reports/junit/*.xml'
            archiveArtifacts allowEmptyArchive: true, artifacts: 'models/*.pt,reports/**'
            script {
                try {
                    allure([
                        includeProperties: false,
                        jdk: '',
                        results: [[path: 'reports/allure-results']]
                    ])
                } catch (err) {
                    echo "Allure plugin is not available or publishing failed: ${err}"
                }
            }
        }
    }
}

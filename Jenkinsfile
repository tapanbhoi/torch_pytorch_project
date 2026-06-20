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

        stage('Generate Allure Report') {
            steps {
                sh '''
                    export JAVA_HOME=/opt/homebrew/opt/openjdk@21
                    export PATH="${JAVA_HOME}/bin:${PATH}"
                    test -d reports/allure-results
                    npx --yes allure-commandline generate reports/allure-results --clean -o reports/allure-report
                    test -f reports/allure-report/index.html
                '''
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
                    publishHTML([
                        allowMissing: true,
                        alwaysLinkToLastBuild: true,
                        keepAll: true,
                        reportDir: 'reports/allure-report',
                        reportFiles: 'index.html',
                        reportName: 'Allure Report'
                    ])
                } catch (err) {
                    echo "HTML Publisher plugin is not available or publishing failed: ${err}"
                }
            }
        }
    }
}

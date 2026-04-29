/**
 * English Exam Analyzer - Common JS
 */

// Format date string
function formatDate(isoStr) {
    if (!isoStr) return '';
    return isoStr.replace('T', ' ').substring(0, 19);
}

// Show a toast notification
function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    document.body.appendChild(toast);
    setTimeout(() => toast.classList.add('show'), 10);
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}
